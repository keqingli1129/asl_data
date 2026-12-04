"""Train the sign LSTM on the keypoint records in DATA_PATH, streaming them from disk.

Each DATA_PATH/WORD/n.npy record is loaded only when its batch is needed, so
the dataset can be far larger than RAM. The model and checkpoint format are the
same as before (see sign_detect.SignLSTM / load_trained_model).

Settings (.env):
    DATA_PATH    folder written by asl-collect / CollectData
    BATCH_SIZE   records per training batch (default 32)
    LEARNING_RATE  Adam learning rate (default 0.001; raise it with larger batches)
    EPOCHS       maximum number of epochs (default 4000; --epochs overrides it)
    MIXED_PRECISION  0 turns off float16 training on the GPU (default on)
    EARLY_STOP_PATIENCE  stop after this many epochs without a better test
                 accuracy (default 15)
    FEATURES     which keypoints the model uses (default hands_pose_face):
                   all              every value: pose, full face mesh, hands (1662)
                   hands_pose_face  hands, upper-body pose, lips, eyes,
                                    eyebrows and nose (566)
                   hands_pose_lips  hands, upper-body pose and lips (338)
                   hands_pose       hands and upper-body pose only (218)
    AUGMENT      0 turns off random changes to training records (default on:
                 small rotation, scale, shift and speed change per video,
                 see asl_data.augment)
    MIRROR       0 stops turning half the training records into their
                 left-handed (mirrored) version (default on; needs AUGMENT)
    SIGNER_AUGMENT  1 also changes each training record the ways signers
                 differ: arm and hand proportions (up to 20%), timing
                 within the sign, and up to 10% of frames skipped
                 (default 0; needs AUGMENT). See asl_data.augment.
    LABEL_SMOOTHING  share of the training target spread over the other
                 words, 0 to turn off (default 0.1). Stops the model from
                 pushing its answers to 100% sure, which it overfits by.
    WEIGHT_DECAY  how strongly AdamW pulls the weights toward zero each step,
                 0 to turn off (default 0.01). Keeps any single weight from
                 growing large enough to memorize one video.
    LSTM_DROPOUT  share of each LSTM's outputs randomly zeroed before the next
                 LSTM during training, 0 to turn off (default 0.2). The next
                 layer cannot rely on any single value, so it learns
                 several ways to recognize each sign.
    LSTM_SIZES   units in each of the three LSTM layers, comma separated
                 (default 256,256,256). Wider layers can learn more detail
                 but take more GPU time per epoch. Saved with the model.
    BODY_NORM    1 places every video relative to the signer's body: the
                 point between the shoulders becomes the center and the
                 shoulder width the unit (default 0: positions in the
                 image). Removes where the signer stands and how big they
                 appear, which differ from signer to signer. Saved with
                 the model.
    HAND_NORM    1 adds each hand's shape on its own as 126 more inputs per
                 frame: every hand point measured from that hand's wrist,
                 in units of the hand's size (default 0). The same
                 handshape then gives the same numbers wherever the hand
                 is and however big it is. Saved with the model.
    VELOCITY     1 adds, for every model input, how much it changed since
                 the previous frame, doubling the inputs (default 0). The
                 model then sees how fast and which way each point moves,
                 which is much of what makes one sign differ from another.
                 Saved with the model.
    SPLIT_DIR    folder with ASL Citizen's train.csv, val.csv and test.csv,
                 which split the videos by signer (see load_split_files).
                 Unset: a random 95% / 5% train / test split of all records.
    VISIBILITY_MASK  1 drops pose points MediaPipe marks as barely visible
                 (mostly guesses for an arm outside the image), keeping a
                 wrist while its hand is found (default 0). Saved with the model.
    FILL_HANDS   1 fills in a hand lost for up to 10 frames, in a straight
                 line across the gap (default 0). Saved with the model.
    TRIM_REST    1 cuts each video to the frames where a hand is found,
                 plus 2 on each side, dropping the hands-down rest at the
                 start and end (default 0). Saved with the model.
    HAND_FACE    1 adds where each hand is relative to the nose and mouth,
                 32 more inputs per frame (default 0). Saved with the model.
    FOUND_FLAGS  1 adds whether each hand was found in each frame, 2 more
                 inputs (default 0). With BODY_NORM a missing hand's (0, 0)
                 is the middle of the chest, so the model needs telling.
                 Saved with the model.
    BLANK_HANDS  1 erases one hand for 20-50% of the video in 30% of the
                 training records, as when MediaPipe loses it, so the
                 model cannot rely on seeing both hands all the time
                 (default 0). Training only; not saved with the model.
    BLANK_PROB   share of training records BLANK_HANDS blanks (default 0.3).
    HANDEDNESS   1 (needs SPLIT_DIR) mirrors every video of each left-handed
                 signer, in all three splits, so the main hand is always the
                 right. A signer is left-handed when their left hand moves
                 more in most of their videos (left_handed_signers). Saved
                 with the model: a left-handed Real_Time user needs their
                 video mirrored. Usually used with MIRROR=0.
    DOMINANT_HAND  1 mirrors each video whose left hand moves more than its
                 right, so the main hand is always the right (default 0).
    SMOOTH       1 averages each value with the frames before and after it
                 (1/4, 1/2, 1/4) to remove jitter (default 0).
    LEVEL_SHOULDERS  1 (needs BODY_NORM) turns each video so the shoulders
                 are level (default 0).
    FINGER_ANGLES  1 adds how much each finger joint bends and how far
                 apart neighbouring fingers are, 38 more inputs (default 0).
                 All four are saved with the model.
    GLOSS_LABELS 1 (needs SPLIT_DIR) labels records by the CSVs' "Gloss"
                 column: 2,731 classes, the sign variants of a word (KNIGHT1
                 to KNIGHT4) kept apart, as in the ASL Citizen paper. 0
                 (default): one class per DATA_PATH/WORD folder (2,303).
    RENAME_LOG   rename.py's log linking the CSVs' original video names to
                 the records (default: VIDEO_PATH/rename_log.csv)

The held-out records are scored every epoch: the test set with the random
split, the validation set with SPLIT_DIR. The saved model is the epoch with
the best held-out accuracy, and the learning rate drops when it stalls. With
SPLIT_DIR the test set (signers never used for any choice) is scored once,
at the end, with the saved model.

Batches group records of similar length (LengthBucketSampler) so they hold
little padding, which keeps large batches small in memory and fast.

Usage:
    asl-train-split
    asl-train-split --epochs 50 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.tensorboard import SummaryWriter

from asl_data.augment import BLANK_PROBABILITY, MIRROR_PROBABILITY, mirror_frames
from asl_data.augment import augment as augment_record
from asl_data.sign_detect import (
    DEVICE,
    LSTM_SIZES,
    SignLSTM,
    get_timestamp,
    left_hand_leads,
    load_actions,
    make_batch,
    prepare_frames,
)
from asl_data.utils.mediapipe_utils import (
    FEATURE_SETS,
    N_KEYPOINT_VALUES,
    feature_indices,
)

DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 4000
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_EARLY_STOP_PATIENCE = 15
DEFAULT_FEATURES = 'hands_pose_face'
DEFAULT_LABEL_SMOOTHING = 0.1
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_LSTM_DROPOUT = 0.2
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


SPLITS = ('train', 'val', 'test')


def split_glosses(split_dir):
    """Every gloss in the "Gloss" column of the three split CSVs, sorted.

    ASL Citizen numbers the variants of a word as separate glosses (KNIGHT1
    to KNIGHT4 are different signs); the video file names, and so the
    DATA_PATH/WORD folders, do not tell them apart.
    """
    glosses = set()
    for split in SPLITS:
        with open(Path(split_dir) / f'{split}.csv', encoding='utf-8', newline='') as f:
            glosses.update(row['Gloss'] for row in csv.DictReader(f))
    return sorted(glosses)


def load_split_files(split_dir, rename_log, data_path, actions, gloss_labels=False):
    """Records and labels of each split listed in split_dir/{train,val,test}.csv.

    The CSVs (ASL Citizen's) name the original videos ("<id>-<WORD>.mp4") in
    their "Video file" column. rename.py's log maps each to its new name
    WORD_n.mp4, whose keypoints asl-collect saved as data_path/WORD/n.npy.
    Returns {split: ([path, ...], [label, ...])}, in CSV order. Stops if any
    video cannot be matched to a record, so a split is never silently smaller.

    Labels are positions in actions: of the record's WORD folder, or with
    gloss_labels=True of the CSV's "Gloss" (actions then being
    split_glosses()), which keeps a word's sign variants apart.
    """
    with open(rename_log, encoding='utf-8', newline='') as f:
        new_names = {row['old_name']: row['new_name'] for row in csv.DictReader(f)}
    label_map = {str(action): num for num, action in enumerate(actions)}
    result = {}
    for split in SPLITS:
        csv_path = Path(split_dir) / f'{split}.csv'
        with open(csv_path, encoding='utf-8', newline='') as f:
            rows = [(row['Video file'], row['Gloss']) for row in csv.DictReader(f)]
        videos = [video for video, _ in rows]
        unlogged = [v for v in videos if v not in new_names]
        if unlogged:
            raise SystemExit(f'{len(unlogged)} videos in {csv_path} are not in the rename log '
                             f'{rename_log}, e.g. {unlogged[:3]}')
        paths, labels, missing, unknown = [], [], [], []
        for video, gloss in rows:
            word, n = Path(new_names[video]).stem.rsplit('_', 1)
            label = gloss if gloss_labels else word
            if label not in label_map:
                unknown.append(label)
                continue
            path = Path(data_path) / word / f'{n}.npy'
            if not path.exists():
                missing.append(str(path))
                continue
            paths.append(str(path))
            labels.append(label_map[label])
        if unknown:
            kind = 'glosses not in the class list' if gloss_labels else 'words not in actions.txt'
            raise SystemExit(f'{len(unknown)} videos in {csv_path} are of {kind}, '
                             f'e.g. {sorted(set(unknown))[:3]}')
        if missing:
            raise SystemExit(f'{len(missing)} videos in {csv_path} have no record, e.g. {missing[:3]}. '
                             f'Run asl-collect first.')
        result[split] = (paths, labels)
    return result


def split_signer_ids(split_dir):
    """{split: [signer ("Participant ID") of each video, in CSV order]}, which
    lines up with load_split_files' records."""
    ids = {}
    for split in SPLITS:
        with open(Path(split_dir) / f'{split}.csv', encoding='utf-8', newline='') as f:
            ids[split] = [row['Participant ID'] for row in csv.DictReader(f)]
    return ids


# Videos per signer looked at to decide their handedness
HANDEDNESS_SAMPLE = 100


def left_handed_signers(paths, signers, max_per_signer=HANDEDNESS_SAMPLE, seed=0):
    """Signers whose left hand leads (left_hand_leads) in more than half of
    up to max_per_signer of their videos. A single video often misleads (in
    two-handed signs both hands move about as much); a signer's majority
    does not. Uses keypoints only, never labels."""
    by_signer = {}
    for path, signer in zip(paths, signers):
        by_signer.setdefault(signer, []).append(path)
    rng = random.Random(seed)
    left = set()
    for signer, videos in by_signer.items():
        sample = videos if len(videos) <= max_per_signer else rng.sample(videos, max_per_signer)
        votes = sum(bool(left_hand_leads(torch.from_numpy(np.load(p).astype(np.float32))[None])[0])
                    for p in sample)
        if votes * 2 > len(sample):
            left.add(signer)
    return left


def split_signers(split_dir):
    """Number of different signers ("Participant ID") in each split's CSV."""
    counts = {}
    for split in SPLITS:
        with open(Path(split_dir) / f'{split}.csv', encoding='utf-8', newline='') as f:
            counts[split] = len({row['Participant ID'] for row in csv.DictReader(f)})
    return counts


def final_report(best_accuracy, best_epoch, n_held, model_path, test=None, signers=None):
    """The closing lines of a run, saying what each number may be used for.

    test is (accuracy, loss, records) when the run used SPLIT_DIR, None for
    the random split. signers is split_signers() for the SPLIT_DIR run.
    """
    if test is None:
        lines = [
            f'Best test accuracy: {best_accuracy:.4f} at epoch {best_epoch} ({n_held} records)',
            '  -> Picked on these same records (random split, same signers as training): optimistic.',
            '     Set SPLIT_DIR for an unbiased test score.',
        ]
    else:
        test_accuracy, test_loss, n_test = test
        signers = signers or {}
        lines = [
            (f'Validation accuracy: {best_accuracy:.4f} at epoch {best_epoch} '
             f'({n_held} records, {signers.get("val", "?")} signers)'),
            '  -> Compare runs and choose settings by THIS number.',
            (f'Test accuracy:       {test_accuracy:.4f} ({n_test} records, {signers.get("test", "?")} signers '
             f'never used for any choice), test_loss {test_loss:.4f}'),
            '  -> Report this number for the run you finally choose. Do not pick runs by it.',
        ]
    lines.append(f'Saved in {model_path}')
    return '\n'.join(lines)


def record_lengths(paths):
    """Frame count of each record, read from the .npy headers only (not the data)."""
    return [np.load(p, mmap_mode='r').shape[0] for p in paths]


class LengthBucketSampler(Sampler):
    """Yields batches of record indices whose frame counts are close together.

    A batch is padded to its longest record, so mixing a 20-frame and a
    450-frame video wastes most of the batch on padding. With shuffle=True,
    each epoch shuffles the records, splits them into pools of pool_batches
    batches, sorts each pool by length and cuts it into batches, then shuffles
    the batch order: batches change every epoch but hold similar lengths.
    With shuffle=False the batches are fixed and sorted by length (evaluation).
    """

    def __init__(self, lengths, batch_size, shuffle=True, pool_batches=50, seed=0):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool_size = batch_size * pool_batches
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        # Pools are whole multiples of batch_size, so only the last batch is short
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        by_length = self.lengths.__getitem__
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            self.epoch += 1
            rng.shuffle(indices)
            pools = [sorted(indices[i:i + self.pool_size], key=by_length)
                     for i in range(0, len(indices), self.pool_size)]
        else:
            pools = [sorted(indices, key=by_length)]
        batches = [pool[i:i + self.batch_size]
                   for pool in pools for i in range(0, len(pool), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


class KeypointDataset(Dataset):
    """Loads one (frames, 1662) record from disk per item. With augment=True
    each load returns a randomly changed copy (see asl_data.augment), mirrored
    with probability mirror_prob, and with signer=True also given another
    signer's proportions and timing, and with blank=True sometimes one hand
    erased for a while (see augment.augment). mirrored (one bool per record)
    first mirrors the records of left-handed signers (HANDEDNESS)."""

    def __init__(self, paths, labels, augment=False, mirror_prob=MIRROR_PROBABILITY, signer=False,
                 blank=False, blank_prob=BLANK_PROBABILITY, mirrored=None):
        self.paths = paths
        self.mirrored = mirrored
        self.labels = labels
        self.augment = augment
        self.mirror_prob = mirror_prob
        self.signer = signer
        self.blank = blank
        self.blank_prob = blank_prob

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        frames = np.load(self.paths[i])
        if self.mirrored is not None and self.mirrored[i]:
            frames = mirror_frames(frames)
        if self.augment:
            # Seed from torch's generator: DataLoader seeds it differently in
            # every worker process, so workers never repeat each other's changes
            rng = np.random.default_rng(int(torch.randint(0, 2**62, ())))
            frames = augment_record(frames, rng, mirror_prob=self.mirror_prob, signer=self.signer,
                                    blank=self.blank, blank_prob=self.blank_prob)
        return frames, self.labels[i]


def collate(items):
    """Pad a batch of records to its longest one (the model skips the padding)."""
    sequences, labels = zip(*items)
    x, lengths = make_batch(sequences)
    return x, lengths, torch.tensor(labels)


def feature_stats(paths, max_videos=NORM_SAMPLE_VIDEOS, seed=0, mirrored=None, **preparation):
    """Per-feature mean and std over the frames of up to max_videos records,
    accumulated in float64 so it never holds more than one record in memory.
    preparation (prepare_frames' options: body_norm, hand_norm, velocity,
    fill_hands, trim_rest, hand_face, visibility_mask, found_flags,
    dominant_hand, smooth, level_shoulders, finger_angles) takes them after
    prepare_frames, over the frames the model reads. mirrored (one bool per
    path) mirrors those records first, as KeypointDataset does."""
    index = range(len(paths))
    sample = index if len(paths) <= max_videos else random.Random(seed).sample(index, max_videos)
    total = total_sq = None
    n = 0
    for i in sample:
        frames = np.load(paths[i]).astype(np.float32)
        if mirrored is not None and mirrored[i]:
            frames = mirror_frames(frames)
        if any(preparation.values()):
            x, lengths = prepare_frames(torch.from_numpy(frames)[None], torch.tensor([len(frames)]), **preparation)
            frames = x[0, :int(lengths[0])].numpy()
        frames = frames.astype(np.float64)
        if total is None:
            total = np.zeros(frames.shape[1])
            total_sq = np.zeros(frames.shape[1])
        total += frames.sum(axis=0)
        total_sq += (frames ** 2).sum(axis=0)
        n += len(frames)
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 0.0))
    return mean.astype(np.float32), (std + 1e-6).astype(np.float32)


def autocast(use_amp):
    """Mixed precision: on the GPU, run the LSTM and Linear layers in float16
    (Tensor Cores); losses and normalization stay in float32."""
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp)


def train_epoch(model, loader, optimizer, loss_fn, scaler, use_amp=False):
    """One pass over loader. Returns (mean loss, accuracy).

    The running totals stay on the GPU and are read once at the end: calling
    .item() every batch would make the CPU wait for the GPU at every step.
    """
    model.train()
    total_loss = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.long, device=DEVICE)
    count = 0
    for x, lengths, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        with autocast(use_amp):
            logits = model(x, lengths)
            loss = loss_fn(logits, y)
        optimizer.zero_grad(set_to_none=True)
        # The scaler keeps small float16 gradients from rounding to zero
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach() * len(y)
        correct += (logits.argmax(dim=1) == y).sum()
        count += len(y)
    return total_loss.item() / count, correct.item() / count


def evaluate(model, loader, use_amp=False):
    """(mean loss, accuracy) of model over every batch of loader."""
    model.eval()
    total_loss = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.long, device=DEVICE)
    total = 0
    with torch.no_grad(), autocast(use_amp):
        for x, lengths, y in loader:
            y = y.to(DEVICE, non_blocking=True)
            logits = model(x.to(DEVICE, non_blocking=True), lengths)
            total_loss += nn.functional.cross_entropy(logits, y, reduction='sum')
            correct += (logits.argmax(dim=1) == y).sum()
            total += len(y)
    if not total:
        return float('nan'), float('nan')
    return total_loss.item() / total, correct.item() / total


class EarlyStopping:
    """Tracks the best test accuracy; stop once it has not improved for
    `patience` epochs in a row."""

    def __init__(self, patience):
        self.patience = patience
        self.best = float('-inf')
        self.best_epoch = 0
        self.bad_epochs = 0

    def update(self, accuracy, epoch):
        """Record this epoch's accuracy. Returns True when it is a new best."""
        if accuracy > self.best:
            self.best, self.best_epoch, self.bad_epochs = accuracy, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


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


def positive_float_from_env(name, default):
    """Read a number > 0 from the environment (.env), or return default."""
    value = os.getenv(name, str(default))
    try:
        number = float(value)
    except ValueError:
        raise SystemExit(f'{name} must be a number, got {value!r}') from None
    if not number > 0:
        raise SystemExit(f'{name} must be greater than 0, got {number}')
    return number


def fraction_from_env(name, default):
    """Read a number from 0 up to (not including) 1 from the environment (.env), or return default."""
    value = os.getenv(name, str(default))
    try:
        number = float(value)
    except ValueError:
        raise SystemExit(f'{name} must be a number, got {value!r}') from None
    if not 0 <= number < 1:
        raise SystemExit(f'{name} must be at least 0 and less than 1, got {number}')
    return number


def make_optimizer(model, learning_rate, weight_decay):
    """AdamW with weight decay on the weight matrices only. Biases just shift
    a layer's output, so shrinking them toward zero does not prevent
    overfitting; they are trained without decay."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': weight_decay},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0},
    ]
    # fused AdamW applies the mixed-precision gradient scaling on the GPU, so
    # the scaler does not have to wait for the GPU to check for overflow each step
    return torch.optim.AdamW(groups, lr=learning_rate, fused=DEVICE.type == 'cuda')


def sizes_from_env(name, default, count=3):
    """Read count comma-separated whole numbers >= 1 from the environment (.env), or return default."""
    value = os.getenv(name)
    if value is None:
        return tuple(default)
    try:
        sizes = tuple(int(part) for part in value.split(','))
    except ValueError:
        raise SystemExit(f'{name} must be {count} whole numbers separated by commas, got {value!r}') from None
    if len(sizes) != count or min(sizes) < 1:
        raise SystemExit(f'{name} must be {count} whole numbers of at least 1, separated by commas, got {value!r}')
    return sizes


def train(epochs=None, workers=None):
    """Train a model. epochs=None reads EPOCHS from .env (default 4000)."""
    print('Training----------------')
    print(f'Device: {DEVICE}')
    load_dotenv()
    data_path = os.getenv('DATA_PATH')
    if not data_path:
        raise SystemExit('DATA_PATH is not set (add it to .env).')
    batch_size = positive_int_from_env('BATCH_SIZE', DEFAULT_BATCH_SIZE)
    learning_rate = positive_float_from_env('LEARNING_RATE', DEFAULT_LEARNING_RATE)
    if epochs is None:
        epochs = positive_int_from_env('EPOCHS', DEFAULT_EPOCHS)
    patience = positive_int_from_env('EARLY_STOP_PATIENCE', DEFAULT_EARLY_STOP_PATIENCE)
    features = os.getenv('FEATURES', DEFAULT_FEATURES)
    if features not in FEATURE_SETS:
        raise SystemExit(f'FEATURES must be one of {", ".join(FEATURE_SETS)}, got {features!r}')
    workers = min(8, os.cpu_count() or 1) if workers is None else workers
    use_amp = DEVICE.type == 'cuda' and os.getenv('MIXED_PRECISION', '1') != '0'
    use_augment = os.getenv('AUGMENT', '1') != '0'
    mirror_prob = MIRROR_PROBABILITY if os.getenv('MIRROR', '1') != '0' else 0.0
    signer_augment = os.getenv('SIGNER_AUGMENT', '0') != '0'
    blank_hands = os.getenv('BLANK_HANDS', '0') != '0'
    blank_prob = float(os.getenv('BLANK_PROB', str(BLANK_PROBABILITY)))
    handedness = os.getenv('HANDEDNESS', '0') != '0'
    label_smoothing = fraction_from_env('LABEL_SMOOTHING', DEFAULT_LABEL_SMOOTHING)
    weight_decay = fraction_from_env('WEIGHT_DECAY', DEFAULT_WEIGHT_DECAY)
    lstm_dropout = fraction_from_env('LSTM_DROPOUT', DEFAULT_LSTM_DROPOUT)
    lstm_sizes = sizes_from_env('LSTM_SIZES', LSTM_SIZES)
    body_norm = os.getenv('BODY_NORM', '0') != '0'
    hand_norm = os.getenv('HAND_NORM', '0') != '0'
    velocity = os.getenv('VELOCITY', '0') != '0'
    fill_hands = os.getenv('FILL_HANDS', '0') != '0'
    trim_rest = os.getenv('TRIM_REST', '0') != '0'
    hand_face = os.getenv('HAND_FACE', '0') != '0'
    visibility_mask = os.getenv('VISIBILITY_MASK', '0') != '0'
    found_flags = os.getenv('FOUND_FLAGS', '0') != '0'
    dominant_hand = os.getenv('DOMINANT_HAND', '0') != '0'
    smooth = os.getenv('SMOOTH', '0') != '0'
    level_shoulders = os.getenv('LEVEL_SHOULDERS', '0') != '0'
    finger_angles = os.getenv('FINGER_ANGLES', '0') != '0'
    if level_shoulders and not body_norm:
        raise SystemExit('LEVEL_SHOULDERS turns the body as part of BODY_NORM; set BODY_NORM=1 too.')
    preparation = {'body_norm': body_norm, 'hand_norm': hand_norm, 'velocity': velocity,
                   'fill_hands': fill_hands, 'trim_rest': trim_rest, 'hand_face': hand_face,
                   'visibility_mask': visibility_mask, 'found_flags': found_flags,
                   'dominant_hand': dominant_hand, 'smooth': smooth, 'level_shoulders': level_shoulders,
                   'finger_angles': finger_angles}
    gloss_labels = os.getenv('GLOSS_LABELS', '0') != '0'
    print(f'Data path:  {os.path.abspath(data_path)}')
    print(f'Batch size: {batch_size}, learning rate: {learning_rate:g}, max epochs: {epochs}, '
          f'early stop after {patience} epochs without improvement, '
          f'data loader workers: {workers}, mixed precision: {"on" if use_amp else "off"}, '
          f'augmentation: {f"on, mirror {mirror_prob:g}{", signer" if signer_augment else ""}{f", blank hands {blank_prob:g}" if blank_hands else ""}{", handedness by signer" if handedness else ""}" if use_augment else "off"}, label smoothing: {label_smoothing:g}, '
          f'weight decay: {weight_decay:g}, LSTM dropout: {lstm_dropout:g}, '
          f'body normalization: {"on" if body_norm else "off"}, '
          f'hand shapes: {"on" if hand_norm else "off"}, velocity: {"on" if velocity else "off"}, '
          f'fill hands: {"on" if fill_hands else "off"}, trim rest: {"on" if trim_rest else "off"}, '
          f'hand to face: {"on" if hand_face else "off"}, '
          f'visibility mask: {"on" if visibility_mask else "off"}, '
          f'found flags: {"on" if found_flags else "off"}, '
          f'dominant hand: {"on" if dominant_hand else "off"}, smooth: {"on" if smooth else "off"}, '
          f'level shoulders: {"on" if level_shoulders else "off"}, '
          f'finger angles: {"on" if finger_angles else "off"}')

    actions = load_actions(data_path)
    print(f'Actions: {len(actions)}')
    paths, labels = list_records(data_path, actions)
    if not paths:
        raise SystemExit(f'No records found in {data_path}. Run asl-collect first.')
    split_dir = os.getenv('SPLIT_DIR')
    if gloss_labels and not split_dir:
        raise SystemExit('GLOSS_LABELS needs SPLIT_DIR (the glosses come from its CSVs).')
    if split_dir:
        rename_log = os.getenv('RENAME_LOG', os.path.join(os.getenv('VIDEO_PATH', 'data'), 'rename_log.csv'))
        if gloss_labels:
            actions = split_glosses(split_dir)
            print(f'Classes: {len(actions)} glosses from the split CSVs (GLOSS_LABELS)')
        splits = load_split_files(split_dir, rename_log, data_path, actions, gloss_labels=gloss_labels)
        (X_train, y_train), (X_held, y_held), (X_test, y_test) = (splits[s] for s in SPLITS)
        if handedness:
            signer_ids = split_signer_ids(split_dir)
            mirrored = {}
            for split in SPLITS:
                left = left_handed_signers(splits[split][0], signer_ids[split])
                mirrored[split] = [s in left for s in signer_ids[split]]
                print(f'Handedness: {len(left)} of {len(set(signer_ids[split]))} {split} signers '
                      f'left-handed, {sum(mirrored[split])} records mirrored')
        held_name = 'val'  # picks the best epoch; the test set is only scored at the end
        print(f'Split: {os.path.abspath(split_dir)} (by signer). {len(X_train)} train, '
              f'{len(X_held)} val, {len(X_test)} test records')
    else:
        X_train, y_train, X_held, y_held = split_records(paths, labels)
        X_test = y_test = None
        held_name = 'test'
        if handedness:
            raise SystemExit('HANDEDNESS needs SPLIT_DIR (it reads each video\'s signer from its CSVs).')
        print(f'{len(paths)} records: {len(X_train)} train, {len(X_held)} test (random split)')

    n_features = np.load(X_train[0], mmap_mode='r').shape[1]
    feature_index = None if features == 'all' else feature_indices(features)
    if feature_index is not None and n_features != N_KEYPOINT_VALUES:
        raise SystemExit(f'FEATURES={features} needs {N_KEYPOINT_VALUES}-value frames from '
                         f'extract_keypoints, but the records have {n_features}. Use FEATURES=all.')
    if any(v for k, v in preparation.items() if k != 'velocity') and n_features != N_KEYPOINT_VALUES:
        raise SystemExit(f'BODY_NORM, HAND_NORM, FILL_HANDS, TRIM_REST, HAND_FACE, VISIBILITY_MASK, FOUND_FLAGS and batch B need {N_KEYPOINT_VALUES}-value frames from '
                         f'extract_keypoints, but the records have {n_features}.')
    model = SignLSTM(n_features, len(actions), lstm_sizes=lstm_sizes, feature_index=feature_index,
                     lstm_dropout=lstm_dropout,
                     **preparation).to(DEVICE)
    n_inputs = model.lstm1.input_size
    print(f'Features: {features}{" + hand shapes" if hand_norm else ""}{" + hand to face" if hand_face else ""}{" + finger angles" if finger_angles else ""}{" + velocity" if velocity else ""}{" + found flags" if found_flags else ""} '
          f'({n_inputs} model inputs per frame from {n_features} values)')
    print(f'Model: LSTM {list(model.lstm_sizes)}, Dense {list(model.dense_sizes)}, '
          f'{sum(p.numel() for p in model.parameters()):,} parameters')
    # Standardize inputs using training records only (held-out videos stay unseen)
    mean, std = feature_stats(X_train, mirrored=mirrored['train'] if handedness else None, **preparation)
    model.feature_mean.copy_(torch.from_numpy(mean))
    model.feature_std.copy_(torch.from_numpy(std))

    # Batch records of similar length together so little of each batch is padding
    train_lengths, held_lengths = record_lengths(X_train), record_lengths(X_held)
    loader_args = {
        'collate_fn': collate,
        'num_workers': workers,
        'pin_memory': DEVICE.type == 'cuda',
        'persistent_workers': workers > 0,
    }
    # Only training records are augmented; held-out records stay as recorded
    train_loader = DataLoader(KeypointDataset(X_train, y_train, augment=use_augment, mirror_prob=mirror_prob,
                                              signer=signer_augment, blank=blank_hands,
                                              blank_prob=blank_prob,
                                              mirrored=mirrored['train'] if handedness else None),
                              batch_sampler=LengthBucketSampler(train_lengths, batch_size, shuffle=True),
                              **loader_args)
    held_loader = DataLoader(KeypointDataset(X_held, y_held, mirrored=mirrored['val'] if handedness else None),
                             batch_sampler=LengthBucketSampler(held_lengths, batch_size, shuffle=False),
                             **loader_args)

    optimizer = make_optimizer(model, learning_rate, weight_decay)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=use_amp)
    # Training loss only: the held-out loss stays plain cross-entropy, comparable across runs
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    # Lower the learning rate when held-out accuracy stops improving
    reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=5, min_lr=0.0001)
    # Stop when held-out accuracy has not improved for this many epochs
    early_stopping = EarlyStopping(patience)
    model_path = f'best_model_{get_timestamp()}.pt'
    # TensorBoard log, one folder per run. View with: uv run tensorboard --logdir Logs
    log_dir = os.path.join('Logs', get_timestamp())
    writer = SummaryWriter(log_dir)
    print(f'TensorBoard log: {os.path.abspath(log_dir)}')

    for epoch in range(1, epochs + 1):
        mean_loss, accuracy = train_epoch(model, train_loader, optimizer, loss_fn, scaler, use_amp)
        # Measure on the held-out records every epoch: training accuracy
        # alone can keep rising while the model only memorizes its videos
        held_loss, held_accuracy = evaluate(model, held_loader, use_amp)
        reduce_lr.step(held_accuracy)
        print(f'Epoch {epoch}: loss {mean_loss:.4f}  categorical_accuracy {accuracy:.4f}  '
              f'{held_name}_loss {held_loss:.4f}  {held_name}_accuracy {held_accuracy:.4f}  '
              f'lr {optimizer.param_groups[0]["lr"]:g}', flush=True)
        writer.add_scalar('loss', mean_loss, epoch)
        writer.add_scalar('categorical_accuracy', accuracy, epoch)
        writer.add_scalar(f'{held_name}_loss', held_loss, epoch)
        writer.add_scalar(f'{held_name}_accuracy', held_accuracy, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # Save the model whenever held-out accuracy improves
        if early_stopping.update(held_accuracy, epoch):
            torch.save({'model_state': model.state_dict(), 'actions': [str(a) for a in actions],
                        'n_features': n_features, 'lstm_sizes': list(model.lstm_sizes),
                        'dense_sizes': list(model.dense_sizes), 'lstm_dropout': lstm_dropout,
                        **preparation, 'gloss_labels': gloss_labels, 'handedness': handedness,
                        'features': features, 'feature_index': feature_index,
                        'split': split_dir or 'random', 'epoch': epoch,
                        f'{held_name}_accuracy': held_accuracy}, model_path)
            print(f'  {held_name}_accuracy improved to {held_accuracy:.4f}, saved {model_path}')
        if early_stopping.should_stop:
            print(f'\nNo {held_name}_accuracy improvement for {patience} epochs, stopping.')
            break

    print('Done---------------------------')
    test = None
    if X_test is not None:
        # Score the unseen test signers once, with the saved (best) model
        checkpoint = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state'])
        test_loader = DataLoader(KeypointDataset(X_test, y_test, mirrored=mirrored['test'] if handedness else None),
                                 batch_sampler=LengthBucketSampler(record_lengths(X_test), batch_size, shuffle=False),
                                 **loader_args)
        test_loss, test_accuracy = evaluate(model, test_loader, use_amp)
        checkpoint.update(test_accuracy=test_accuracy, test_loss=test_loss)
        torch.save(checkpoint, model_path)
        writer.add_scalar('test_accuracy', test_accuracy, early_stopping.best_epoch)
        test = (test_accuracy, test_loss, len(X_test))
    writer.close()
    print(final_report(early_stopping.best, early_stopping.best_epoch, len(X_held), model_path,
                       test=test, signers=split_signers(split_dir) if split_dir else None))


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
