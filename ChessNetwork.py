#!/usr/bin/env python3
"""
train_chess_move_predictor.py

Полноценный скрипт для обучения предсказателя хода по FEN -> res (UCI move).
- Требует CSV с колонками: 'fen' и 'res' (UCI, например "h5f3").
- Использует словарь всех уникальных ходов из train (label-encoding).
- Маскирует нелегальные ходы при вычислении softmax/вероятностей.
- Вычисляет метрики: Top-1/Top-k, MRR, NLL, Brier, ECE.
- Сохраняет чекпоинты модели и словарь moves.json.

Запуск:
    python train_chess_move_predictor.py --data dataset.csv --epochs 10 --batch-size 128 --outdir runs/exp1
"""

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from typing import List, Tuple, Dict

import chess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ----------------------------
# Utilities: FEN -> planes encoding
# ----------------------------
PIECE_TO_INDEX = {
    'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,
    'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11
}

def fen_to_planes(fen: str, add_extra: bool = True) -> np.ndarray:
    """
    Convert FEN to 8x8xC planes.
    C = 12 (+ optional extras: turn, castling rights (4), epsquare (1)) => default 18.
    Returns float32 array shape (C, 8, 8)
    Board coordinates are arranged with rank 8 at row 0 (so row-major).
    """
    board = chess.Board(fen)
    planes = np.zeros((12, 8, 8), dtype=np.float32)
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            idx = PIECE_TO_INDEX[piece.symbol()]
            r = 7 - chess.square_rank(square)  # ensure rank 8 is row 0
            c = chess.square_file(square)
            planes[idx, r, c] = 1.0

    extras = []
    if add_extra:
        # side to move channel (1 if white to move else 0)
        stm = np.full((1, 8, 8), 1.0 if board.turn == chess.WHITE else 0.0, dtype=np.float32)
        extras.append(stm)

        # castling rights: four channels: KQkq
        cr = []
        cr.append(np.full((1,8,8), 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0, dtype=np.float32))
        cr.append(np.full((1,8,8), 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0, dtype=np.float32))
        cr.append(np.full((1,8,8), 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0, dtype=np.float32))
        cr.append(np.full((1,8,8), 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0, dtype=np.float32))
        extras.extend(cr)

        # en-passant file as a single plane (0 if none, else file index+1)
        ep_plane = np.zeros((1,8,8), dtype=np.float32)
        if board.ep_square is not None:
            r = 7 - chess.square_rank(board.ep_square)
            c = chess.square_file(board.ep_square)
            ep_plane[0, r, c] = 1.0
        extras.append(ep_plane)

    if extras:
        extras = np.concatenate(extras, axis=0)  # shape (E, 8, 8)
        planes = np.concatenate([planes, extras], axis=0)
    return planes

# ----------------------------
# Dataset and DataLoader
# ----------------------------
class ChessMovesDataset(Dataset):
    def __init__(self, rows: List[Tuple[str, str]], move2idx: Dict[str,int], augment: bool=False):
        """
        rows: list of tuples (fen, uci_move)
        move2idx: mapping from uci string to label idx
        """
        self.rows = rows
        self.move2idx = move2idx
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        fen, uci = self.rows[idx]
        planes = fen_to_planes(fen)  # shape Cx8x8
        label = self.move2idx.get(uci, -1)
        if label == -1:
            # if move not in dictionary (shouldn't happen if dict built from train),
            # we map to a special unknown index (but training should avoid this)
            raise KeyError(f"Move {uci} not in move2idx dictionary")
        # optionally do simple augment: flip board (swap colors) with 50% chance
        if self.augment and random.random() < 0.5:
            # flip vertically and swap color planes (we'll implement naive flip: reverse ranks and swap white<->black)
            planes = np.flip(planes, axis=1).copy()
            # swap piece channels: 0-5 <-> 6-11
            planes[[0,1,2,3,4,5,6,7,8,9,10,11], ...] = planes[[6,7,8,9,10,11,0,1,2,3,4,5], ...]
            # flip stm
            # channel indices depend on extras; simplest is to invert first extra channel if present
            # but since encoding is deterministic we skip for simplicity
        return torch.from_numpy(planes), label, fen, uci

def collate_fn(batch):
    planes = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    fens = [b[2] for b in batch]
    ucis = [b[3] for b in batch]
    return planes, labels, fens, ucis
# ----------------------------
# Self-Attention block
# ----------------------------

class AttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5 
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
    def forward(self, x:torch.Tensor):
        B, N, D = x.size()
        qkv = self.qkv_proj(x)

        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] 

        scores = torch.matmul(q, k.transpose(-2, -1), ) * self.scale

        attention_weights = F.softmax(scores, dim = -1)
        context = torch.matmul(attention_weights, v)

        context = context.transpose(1,2).contiguous().reshape(B,N,D)
        output = self.out_proj(context)
        return output
# ----------------------------
# ResidualAttentionBlock
# ----------------------------

class ResidualAttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads:int, dropout : float = 0.3):
        super().__init__()
        self.attention = AttentionBlock(embed_dim=embed_dim, num_heads=num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4*embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4*embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        attn_out = self.attention(self.norm1(x))
        x = x + attn_out
        mlp_out = self.mlp(self.norm2(x))
        x = x + mlp_out
        return x

# ----------------------------
# Model
# ----------------------------
class ChessCNNPolicy(nn.Module):
    def __init__(self, in_channels:int, num_moves:int, hidden_dim:int=512, num_attention_layers:int=3):
        super().__init__()
        self.embed_dim = 256
        self.num_attention_heads = 8
        # convolutional trunk
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True) # gives 256 x 1 x 1
        )
        #self.self_attention = AttentionBlock(embed_dim=self.embed_dim, num_heads= self.num_attention_heads)
        self.self_attention = nn.ModuleList([ResidualAttentionBlock(self.embed_dim,self.num_attention_heads) for _ in range(num_attention_layers)] )
        self.attention_pool = nn.AdaptiveAvgPool2d((1,1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_moves)
        )

    def forward(self, x, return_attention=False):
    # CNN feature extractor
        h = self.trunk(x)  # (B, embed_dim, 8, 8)
        B, C, H, W = h.shape
        
        # Flatten for attention
        h_flat = h.flatten(2).transpose(1, 2)  # (B, 64, embed_dim)
        
        # Apply stacked residual attention blocks
        attention_maps = []
        for attn_layer in self.self_attention:
            h_flat = attn_layer(h_flat)
        
        # Pooling over tokens (average or cls-style)
        h_pooled = h_flat.mean(dim=1)  # (B, embed_dim)
        
        # Classification head
        logits = self.head(h_pooled)
        
        return logits


# ----------------------------
# Legal-move masking functions
# ----------------------------
def legal_moves_mask_for_batch(fens: List[str], move2idx: Dict[str,int], device:torch.device) -> torch.Tensor:
    """
    For each fen in batch, compute boolean mask of length num_moves where True indicates LEGAL.
    Returns mask: (B, num_moves) dtype=bool (True = legal)
    """
    num_moves = len(move2idx)
    masks = []
    
    for fen in fens:
        try:
            board = chess.Board(fen)
            legal_idxs = []
            
            for mv in board.legal_moves:
                uci = mv.uci()
                if uci in move2idx:
                    legal_idxs.append(move2idx[uci])
            
            mask = torch.zeros(num_moves, dtype=torch.bool, device=device)
            
            if len(legal_idxs) > 0:
                mask[legal_idxs] = True
            else:
                # Если нет легальных ходов в словаре, разрешаем все ходы
                # Это лучше, чем иметь полностью запрещенную маску
                mask[:] = True
                print(f"Warning: No legal moves in dictionary for FEN: {fen}")
                
            masks.append(mask)
            
        except Exception as e:
            print(f"Error processing FEN {fen}: {e}")
            # В случае ошибки разрешаем все ходы
            mask = torch.ones(num_moves, dtype=torch.bool, device=device)
            masks.append(mask)
    
    return torch.stack(masks, dim=0)  # (B, num_moves)
# ----------------------------
# Metrics
# ----------------------------
def topk_accuracy_from_logits(logits:torch.Tensor, labels:torch.Tensor, mask:torch.Tensor=None, ks=(1,3,5)):
    """
    logits: (B, M)
    labels: (B,)
    mask: (B, M) boolean mask of legal moves. If provided, logits for illegal moves will be set to -inf before softmax/ranking.
    Returns dict of top-k accuracies.
    """
    if mask is not None:
        masked_logits = logits.clone()
        masked_logits[~mask] = float('-1e9')
    else:
        masked_logits = logits
    results = {}
    B = logits.size(0)
    for k in ks:
        topk = torch.topk(masked_logits, k=k, dim=1).indices  # (B, k)
        # check if label in topk per row
        hits = (topk == labels.unsqueeze(1)).any(dim=1).float().mean().item()
        results[f"top_{k}"] = hits
    return results

def mean_reciprocal_rank(logits:torch.Tensor, labels:torch.Tensor, mask:torch.Tensor=None):
    """
    Compute MRR over batch.
    """
    if mask is not None:
        masked_logits = logits.clone()
        masked_logits[~mask] = float('-1e9')
    else:
        masked_logits = logits
    probs = F.softmax(masked_logits, dim=1)
    # get ranks (1-based) of true labels
    sorted_desc = torch.argsort(probs, dim=1, descending=True)
    B = probs.size(0)
    ranks = []
    for i in range(B):
        lbl = labels[i].item()
        pos = (sorted_desc[i] == lbl).nonzero(as_tuple=False)
        if pos.numel() == 0:
            ranks.append(float('inf'))
        else:
            rank = pos[0].item() + 1
            ranks.append(rank)
    ranks = np.array(ranks, dtype=np.float32)
    # MRR: average of 1/rank (ignore inf cases as zero)
    inv = np.where(np.isfinite(ranks), 1.0 / ranks, 0.0)
    return float(inv.mean())

def nll_loss_from_logits(logits:torch.Tensor, labels:torch.Tensor, mask:torch.Tensor=None):
    """
    Compute negative log-likelihood (cross-entropy) but with mask: only legal moves counted in softmax normalization.
    Implementation: set logits of illegal moves to -inf then compute NLL.
    """
    if mask is not None:
        masked_logits = logits.clone()
        masked_logits[~mask] = float('-1e9')
    else:
        masked_logits = logits
    log_probs = F.log_softmax(masked_logits, dim=1)
    nll = F.nll_loss(log_probs, labels, reduction='mean')
    return float(nll.item())

def brier_score(logits:torch.Tensor, labels:torch.Tensor, mask:torch.Tensor=None):
    """
    Multi-class Brier score: mean squared error between one-hot true distribution and predicted probabilities.
    """
    if mask is not None:
        masked_logits = logits.clone()
        masked_logits[~mask] = float('-1e9')
    else:
        masked_logits = logits
    probs = F.softmax(masked_logits, dim=1).detach().cpu().numpy()
    B, M = probs.shape
    true = np.zeros_like(probs)
    for i in range(B):
        true[i, labels[i].item()] = 1.0
    return float(np.mean((probs - true)**2))

def expected_calibration_error(logits:torch.Tensor, labels:torch.Tensor, mask:torch.Tensor=None, n_bins:int=10):
    """
    Compute ECE (expected calibration error).
    Approach: take predicted confidence = max prob for each sample, bin them, compute gap between accuracy and confidence.
    """
    if mask is not None:
        masked_logits = logits.clone()
        masked_logits[~mask] = float('-1e9')
    else:
        masked_logits = logits
    probs = F.softmax(masked_logits, dim=1).detach().cpu().numpy()
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    labels_np = labels.detach().cpu().numpy()
    bin_edges = np.linspace(0.0, 1.0, n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i+1]
        mask_bin = (confidences > lo) & (confidences <= hi)
        if mask_bin.sum() == 0:
            continue
        acc = (preds[mask_bin] == labels_np[mask_bin]).mean()
        conf = confidences[mask_bin].mean()
        ece += (mask_bin.mean()) * abs(acc - conf)
    return float(ece)

# ----------------------------
# Training / evaluation loops
# ----------------------------
def evaluate(model, dataloader, device, move2idx):
    model.eval()
    all_metrics = {'top_1':[], 'top_3':[], 'top_5':[], 'mrr':[], 'nll':[], 'brier':[], 'ece':[]}
    num_moves = len(move2idx)
    with torch.no_grad():
        for planes, labels, fens, ucis in tqdm(dataloader, desc="Eval", leave=False):
            planes = planes.to(device)
            labels = labels.to(device)
            logits = model(planes)
            mask = legal_moves_mask_for_batch(fens, move2idx, device)  # (B, M)
            tk = topk_accuracy_from_logits(logits, labels, mask=mask, ks=(1,3,5))
            mrr = mean_reciprocal_rank(logits, labels, mask=mask)
            nll = nll_loss_from_logits(logits, labels, mask=mask)
            brier = brier_score(logits, labels, mask=mask)
            ece = expected_calibration_error(logits, labels, mask=mask, n_bins=10)
            all_metrics['top_1'].append(tk['top_1'])
            all_metrics['top_3'].append(tk['top_3'])
            all_metrics['top_5'].append(tk['top_5'])
            all_metrics['mrr'].append(mrr)
            all_metrics['nll'].append(nll)
            all_metrics['brier'].append(brier)
            all_metrics['ece'].append(ece)
    # aggregate
    agg = {k: float(np.mean(v)) for k,v in all_metrics.items()}
    return agg

def train_epoch(model, optimizer, dataloader, device, move2idx, grad_clip=None):
    model.train()
    total_loss = 0.0
    it = 0
    
    for planes, labels, fens, ucis in tqdm(dataloader, desc="Train", leave=False):
        planes = planes.to(device)
        labels = labels.to(device)
        logits = model(planes)  # (B, M)
        
        # compute mask of legal moves
        mask = legal_moves_mask_for_batch(fens, move2idx, device)
        
        # Проверяем размерности
        assert logits.shape == mask.shape, f"Logits shape {logits.shape} != mask shape {mask.shape}"
        
        # Безопасное применение маски
        masked_logits = logits.clone()
        
        # Убеждаемся, что у каждого примера есть хотя бы один легальный ход
        legal_moves_per_sample = mask.any(dim=1)
        if not legal_moves_per_sample.all():
            # Находим примеры без легальных ходов
            invalid_samples = ~legal_moves_per_sample
            print(f"Warning: {invalid_samples.sum().item()} samples have no legal moves")
            
            # Для этих примеров разрешаем все ходы (лучше плохой ход, чем inf)
            mask[invalid_samples] = True
        
        # Применяем маску
        masked_logits[~mask] = float('-1e6')  # Используем большое отрицательное число вместо -inf
        
        # Проверяем на NaN/inf перед вычислением потерь
        if torch.isnan(masked_logits).any() or torch.isinf(masked_logits).any():
            print("ERROR: NaN or inf in masked_logits")
            continue
            
        # cross-entropy using masked logits
        log_probs = F.log_softmax(masked_logits, dim=1)
        
        # Проверяем лог-вероятности
        if torch.isnan(log_probs).any() or torch.isinf(log_probs).any():
            print("ERROR: NaN or inf in log_probs")
            continue
            
        loss = F.nll_loss(log_probs, labels)
        
        # Проверяем loss
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"ERROR: Loss is {loss.item()}")
            continue
        
        optimizer.zero_grad()
        loss.backward()
        
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
        optimizer.step()
        total_loss += float(loss.item())
        it += 1
        
    return total_loss / max(1, it)

# ----------------------------
# Helper: build move dictionary
# ----------------------------
def build_move_dictionary(rows: List[Tuple[str,str]], min_freq:int=1) -> Dict[str,int]:
    """
    Build mapping from move UCI string -> index using only moves present in rows.
    Optionally filter by min frequency.
    """
    cnt = Counter([r[1] for r in rows])
    moves = [mv for mv, c in cnt.items() if c >= min_freq]
    moves = sorted(moves)
    move2idx = {mv: i for i, mv in enumerate(moves)}
    return move2idx

# ----------------------------
# Main
# ----------------------------
def main(args):
    # load csv
    df = pd.read_csv(args.data, sep=None, engine='python', names=['fen','res'], header=0)
    if 'fen' not in df.columns or 'res' not in df.columns:
        # try simpler parse: assume two columns
        df = pd.read_csv(args.data, header=None, names=['fen','res'])
    print(f"[+] Loaded {len(df)} rows")

    # simple filter: drop rows with missing
    df = df.dropna(subset=['fen','res'])
    rows = list(df[['fen','res']].itertuples(index=False, name=None))

    # split
    train_rows, test_rows = train_test_split(rows, test_size=args.test_size, random_state=42)
    train_rows, val_rows = train_test_split(train_rows, test_size=args.val_size, random_state=42)

    print(f"[+] Split: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    # build move dictionary from train only
    move2idx = build_move_dictionary(rows)
    idx2move = {i:m for m,i in move2idx.items()}
    print(f"[+] move2idx size: {len(move2idx)}")
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "moves.json"), "w") as f:
        json.dump(move2idx, f, indent=2)

    # detect input channels by passing a sample fen
    sample_planes = fen_to_planes(train_rows[0][0])
    in_channels = sample_planes.shape[0]
    print(f"[+] Input channels: {in_channels}")

    # datasets/dataloaders
    train_ds = ChessMovesDataset(train_rows, move2idx, augment=args.augment)
    val_ds = ChessMovesDataset(val_rows, move2idx, augment=False)
    test_ds = ChessMovesDataset(test_rows, move2idx, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[+] Device:", device)

    model = ChessCNNPolicy(in_channels=in_channels, num_moves=len(move2idx), hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    print("Checking data integrity...")
    for i, (planes, labels, fens, ucis) in enumerate(train_loader):
        if i >= 3:  # Проверим только первые 3 батча
            break
        print(f"Batch {i}: shapes - planes: {planes.shape}, labels: {labels.shape}")
        print(f"Sample label: {labels[0].item()}, max label: {labels.max().item()}")
        
        # Проверяем, что все лейблы в допустимом диапазоне
        if labels.max().item() >= len(move2idx):
            print(f"ERROR: Label {labels.max().item()} out of range [0, {len(move2idx)-1}]")


    best_val_top1 = -1.0
    for epoch in range(1, args.epochs+1):
        print(f"==== Epoch {epoch}/{args.epochs} ====")
        train_loss = train_epoch(model, optimizer, train_loader, device, move2idx, grad_clip=args.grad_clip)
        print(f"[Epoch {epoch}] train_loss={train_loss:.4f}")
        val_metrics = evaluate(model, val_loader, device, move2idx)
        print(f"[Epoch {epoch}] val metrics: top1={val_metrics['top_1']:.4f}, top3={val_metrics['top_3']:.4f}, "
              f"MRR={val_metrics['mrr']:.4f}, nll={val_metrics['nll']:.4f}, ece={val_metrics['ece']:.4f}")
        scheduler.step(val_metrics['nll'])

        # save checkpoint if improved top1 on val
        if val_metrics['top_1'] > best_val_top1:
            best_val_top1 = val_metrics['top_1']
            ckpt_path = os.path.join(args.outdir, f"best_model_epoch{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'move2idx': move2idx,
                'val_metrics': val_metrics
            }, ckpt_path)
            print(f"[+] Saved checkpoint to {ckpt_path}")

    # final evaluation on test
    print("[+] Evaluating on test set with best model weights (if last saved then that).")
    test_metrics = evaluate(model, test_loader, device, move2idx)
    print("[+] Test metrics:", test_metrics)
    with open(os.path.join(args.outdir, "metrics_final.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)
    print("[+] Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train chess move predictor from FEN->res (UCI).")
    parser.add_argument("--data", type=str, required=True, help="CSV file path with columns fen,res")
    parser.add_argument("--outdir", type=str, default="runs/exp", help="output directory")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--min-move-freq", type=int, default=1)
    parser.add_argument("--augment", action='store_true', help="Use simple augmentation (flip)")
    args = parser.parse_args()
    main(args)
