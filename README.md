# ChessNetworkCNN
## Description
Code for PyTorch-based convolutional neural network trained to predict the next chess move from a given FEN position.
## Usage
1) Install requirments
``` bash
pip install -r requirements.txt
```
2) Prepare a dataset as CSV file, where each row include fen and uci columns
Example:
``` python
fen,uci
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1,e2e4
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1,c7c5
```
3) Run training
``` bash
python ChessNetwork.py --data fens_training_set.csv --epochs 10 --batch-size 128 --outdir ./ChessModel
```
## Metrics
1) top_1 - accuracy for top_1 predicted move
2) top_3 - accuracy among top 3 predictions
3) MRR - mean reciprocal rank
4) NLL - negative log-likelihood
5) ECE - expected calibration error

## [Trained model](https://huggingface.co/G1Gru/ChessPredicModel)
