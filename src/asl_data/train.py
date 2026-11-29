"""Train the sign LSTM on the keypoint records in DATA_PATH, streaming them from disk.

Each DATA_PATH/WORD/n.npy record is loaded only when its batch is needed, so
the dataset can be far larger than RAM. The model and checkpoint format are the
same as before (see sign_detect.SignLSTM / load_trained_model).

Settings (.env):
    DATA_PATH    folder written by asl-collect / CollectData
    BATCH_SIZE   records per training batch (default 32)
    EPOCHS       maximum number of epochs (default 4000; --epochs overrides it)

Usage:
    asl-train
    asl-train --epochs 50 --workers 8
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from asl_data.sign_detect import (
    DEVICE,
    SignLSTM,
    get_timestamp,
    load_actions,
    make_batch,
)
from asl_data.utils.stop_at_accuracy import StopAtAccuracy

DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 4000
# Videos used to estimate the per-feature mean/std. A few thousand videos
# (hundreds of thousands of frames) give the same values as the full set.
NORM_SAMPLE_VIDEOS = 5000


def list_records(data_path, actions):
    """Return ([path, ...], [label, ...]) for every DATA_PATH/WORD/n.npy record."""
    label_map = {label: num for num, label in enumerate(actions)}
    paths, labels = [], []
    for action in actions:
        action_dir = Path(data_path) / action
        if not action_dir.is_dir():
            print(f'  warning: no collected data for {action}')
            continue
        for p in sorted(action_dir.glob('*.npy'), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            if p.stem.isdigit():  # skip leftover *.tmp.npy files
                paths.append(str(p))
                labels.append(label_map[action])
    return paths, labels


def split_records(paths, labels, test_size=0.05, seed=0):
    """Stratified train/test split. Words with a single record go to train only
    (a stratified split needs at least two records per word)."""
    counts = np.bincount(labels)
    single = [i for i, y in enumerate(labels) if counts[y] < 2]
    multi = [i for i, y in enumerate(labels) if counts[y] >= 2]
    train_idx, test_idx = train_test_split(
        multi, test_size=test_size, stratify=[labels[i] for i in multi], random_state=seed)
    train_idx = train_idx + single
    return ([paths[i] for i in train_idx], [labels[i] for i in train_idx],
            [paths[i] for i in test_idx], [labels[i] for i in test_idx])


class KeypointDataset(Dataset):
    """Loads one (frames, 1662) record from disk per item."""

    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return np.load(self.paths[i]), self.labels[i]


def collate(items):
    """Pad a batch of records to its longest one (the model skips the padding)."""
    sequences, labels = zip(*items)
    x, lengths = make_batch(sequences)
    return x, lengths, torch.tensor(labels)


def feature_stats(paths, max_videos=NORM_SAMPLE_VIDEOS, seed=0):
    """Per-feature mean and std over the frames of up to max_videos records,
    accumulated in float64 so it never holds more than one record in memory."""
    sample = paths if len(paths) <= max_videos else random.Random(seed).sample(paths, max_videos)
    total = total_sq = None
    n = 0
    for p in sample:
        frames = np.load(p).astype(np.float64)
        if total is None:
            total = np.zeros(frames.shape[1])
            total_sq = np.zeros(frames.shape[1])
        total += frames.sum(axis=0)
        total_sq += (frames ** 2).sum(axis=0)
        n += len(frames)
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 0.0))
    return mean.astype(np.float32), (std + 1e-6).astype(np.float32)


def evaluate(model, loader):
    """Accuracy of model on every batch of loader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, lengths, y in loader:
            logits = model(x.to(DEVICE), lengths)
            correct += (logits.argmax(dim=1).cpu() == y).sum().item()
            total += len(y)
    return correct / total if total else float('nan')


def positive_int_from_env(name, default):
    """Read a whole number >= 1 from the environment (.env), or return default."""
    value = os.getenv(name, str(default))
    try:
        number = int(value)
    except ValueError:
        raise SystemExit(f'{name} must be a whole number, got {value!r}') from None
    if number < 1:
        raise SystemExit(f'{name} must be at least 1, got {number}')
    return number


def train(epochs=None, workers=None):
    """Train a model. epochs=None reads EPOCHS from .env (default 4000)."""
    print('Training----------------')
    print(f'Device: {DEVICE}')
    load_dotenv()
    data_path = os.getenv('DATA_PATH')
    if not data_path:
        raise SystemExit('DATA_PATH is not set (add it to .env).')
    batch_size = positive_int_from_env('BATCH_SIZE', DEFAULT_BATCH_SIZE)
    if epochs is None:
        epochs = positive_int_from_env('EPOCHS', DEFAULT_EPOCHS)
    workers = min(8, os.cpu_count() or 1) if workers is None else workers
    print(f'Data path:  {os.path.abspath(data_path)}')
    print(f'Batch size: {batch_size}, max epochs: {epochs}, data loader workers: {workers}')

    actions = load_actions(data_path)
    print(f'Actions: {len(actions)}')
    paths, labels = list_records(data_path, actions)
    if not paths:
        raise SystemExit(f'No records found in {data_path}. Run asl-collect first.')
    X_train, y_train, X_test, y_test = split_records(paths, labels)
    print(f'{len(paths)} records: {len(X_train)} train, {len(X_test)} test')

    n_features = np.load(X_train[0], mmap_mode='r').shape[1]
    model = SignLSTM(n_features, len(actions)).to(DEVICE)
    print(f'Model: LSTM {list(model.lstm_sizes)}, Dense {list(model.dense_sizes)}, '
          f'{sum(p.numel() for p in model.parameters()):,} parameters')
    # Standardize inputs using training records only (test videos stay unseen)
    mean, std = feature_stats(X_train)
    model.feature_mean.copy_(torch.from_numpy(mean))
    model.feature_std.copy_(torch.from_numpy(std))

    loader_args = {
        'batch_size': batch_size,
        'collate_fn': collate,
        'num_workers': workers,
        'pin_memory': DEVICE.type == 'cuda',
        'persistent_workers': workers > 0,
    }
    train_loader = DataLoader(KeypointDataset(X_train, y_train), shuffle=True, **loader_args)
    test_loader = DataLoader(KeypointDataset(X_test, y_test), shuffle=False, **loader_args)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    # Lower the learning rate when accuracy stops improving
    reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=5, min_lr=0.0001)
    stop_at_accuracy = StopAtAccuracy(target_accuracy=0.95)
    model_path = f'best_model_{get_timestamp()}.pt'
    # TensorBoard log, one folder per run. View with: uv run tensorboard --logdir Logs
    log_dir = os.path.join('Logs', get_timestamp())
    writer = SummaryWriter(log_dir)
    print(f'TensorBoard log: {os.path.abspath(log_dir)}')
    best_accuracy = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct = 0.0, 0
        for x, lengths, y in train_loader:
            y = y.to(DEVICE)
            logits = model(x.to(DEVICE), lengths)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
        accuracy = correct / len(X_train)
        reduce_lr.step(accuracy)
        print(f'Epoch {epoch}: loss {total_loss / len(X_train):.4f}  categorical_accuracy {accuracy:.4f}  '
              f'lr {optimizer.param_groups[0]["lr"]:g}', flush=True)
        writer.add_scalar('loss', total_loss / len(X_train), epoch)
        writer.add_scalar('categorical_accuracy', accuracy, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # Save the model whenever accuracy improves
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({'model_state': model.state_dict(), 'actions': [str(a) for a in actions],
                        'n_features': n_features, 'lstm_sizes': list(model.lstm_sizes),
                        'dense_sizes': list(model.dense_sizes)}, model_path)
            print(f'  categorical_accuracy improved to {accuracy:.4f}, saved {model_path}')
        if stop_at_accuracy.should_stop(accuracy):
            break
    writer.close()

    print('Done---------------------------')
    print('Test---------------------------')
    print(f'Test accuracy: {evaluate(model, test_loader):.4f} ({len(X_test)} records)')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--epochs', type=int, default=None,
                        help=f'maximum epochs (default: EPOCHS in .env, else {DEFAULT_EPOCHS})')
    parser.add_argument('--workers', type=int, default=None,
                        help='processes loading records from disk (default: min(8, CPU cores))')
    args = parser.parse_args()
    train(epochs=args.epochs, workers=args.workers)


if __name__ == '__main__':
    main()
