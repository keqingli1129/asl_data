"""A stripped-down version of sign_detect.SignLSTM: 3 LSTM layers, then 3 Dense layers.

No frame preparation, standardization, feature selection or dropout: the raw
frames go straight into the LSTMs.

forward takes the same (x, lengths) as SignLSTM, so sign_detect.make_batch and
sign_detect.predict work with it unchanged.

Run it to train on the records in DATA_PATH (.env):
    uv run python -m asl_data.simple_model --epochs 50
"""
import argparse
import os

import numpy as np
import torch
from dotenv import load_dotenv
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader

from asl_data.sign_detect import DEVICE, get_timestamp, load_actions
from asl_data.train import KeypointDataset, collate, list_records, split_records


class SimpleLSTM(nn.Module):
    """LSTM 256 -> LSTM 256 -> LSTM 256 -> Dense 256 (ReLU) -> Dense 128 (ReLU) -> Dense n_classes.

    x is a padded batch, shape (batch, frames, n_features); lengths holds each
    sequence's real frame count. Packing makes the LSTMs skip the padding, so
    the output is read at each video's last real frame, not at its padding.
    """
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, 256, batch_first=True)
        self.lstm2 = nn.LSTM(256, 256, batch_first=True)
        self.lstm3 = nn.LSTM(256, 256, batch_first=True)
        self.dense1 = nn.Linear(256, 256)
        self.dense2 = nn.Linear(256, 128)
        self.dense3 = nn.Linear(128, n_classes)  # logits; apply softmax outside
        self.relu = nn.ReLU()

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm1(packed)
        packed, _ = self.lstm2(packed)
        _, (h_n, _) = self.lstm3(packed)
        x = h_n[-1]  # last LSTM's hidden state at each video's last real frame
        x = self.relu(self.dense1(x))
        x = self.relu(self.dense2(x))
        return self.dense3(x)


def train(epochs=50, batch_size=32, learning_rate=0.001):
    load_dotenv()
    data_path = os.getenv('DATA_PATH')
    if not data_path:
        raise SystemExit('DATA_PATH is not set (add it to .env).')

    # Data: every DATA_PATH/WORD/n.npy record, split into train and test
    actions = load_actions(data_path)
    paths, labels = list_records(data_path, actions)
    X_train, y_train, X_test, y_test = split_records(paths, labels)
    print(f'Device: {DEVICE}, {len(actions)} words, {len(X_train)} train / {len(X_test)} test records')
    # collate pads each batch to its longest record and returns (x, lengths, y)
    train_loader = DataLoader(KeypointDataset(X_train, y_train), batch_size=batch_size,
                              shuffle=True, collate_fn=collate)
    test_loader = DataLoader(KeypointDataset(X_test, y_test), batch_size=batch_size, collate_fn=collate)

    n_features = np.load(X_train[0], mmap_mode='r').shape[1]
    model = SimpleLSTM(n_features, len(actions)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    model_path = f'simple_model_{get_timestamp()}.pt'
    best_accuracy = -1.0

    for epoch in range(1, epochs + 1):
        # Train: one pass over the training records
        model.train()
        total_loss, correct, count = 0.0, 0, 0
        for x, lengths, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x, lengths)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += len(y)

        # Test: accuracy on records the model never trains on
        model.eval()
        test_correct, test_count = 0, 0
        with torch.no_grad():
            for x, lengths, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                test_correct += (model(x, lengths).argmax(dim=1) == y).sum().item()
                test_count += len(y)
        test_accuracy = test_correct / test_count

        print(f'Epoch {epoch}: loss {total_loss / count:.4f}  accuracy {correct / count:.4f}  '
              f'test_accuracy {test_accuracy:.4f}', flush=True)

        # Keep the epoch with the best test accuracy
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save({'model_state': model.state_dict(), 'actions': list(actions),
                        'n_features': n_features}, model_path)
            print(f'  saved {model_path}')

    print(f'Best test accuracy: {best_accuracy:.4f}, saved in {model_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train SimpleLSTM on the records in DATA_PATH.')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
