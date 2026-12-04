"""Helpers shared by the preprocessing lessons: load a sample record, name
its columns, and save pictures.

Run any lesson from the project folder, e.g.
    uv run python learn/preprocessing/00_the_record.py
Pictures go to learn/preprocessing/out/.
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # write PNG files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from asl_data.utils.mediapipe_utils import (
    FACE_START,
    HAND_POINTS,
    LEFT_HAND_START,
    POSE_POINTS,
    POSE_VALUES,
    RIGHT_HAND_START,
    XYZ,
)

PROJECT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'out'

# A real ASL Citizen record used by every lesson: the sign APPLE, 97 frames,
# signed with the right hand (found in 37 frames), elbows often out of view.
SAMPLE = PROJECT / 'MP_Data' / 'APPLE' / '10.npy'

# MediaPipe's names for the 33 pose points ("left" = the person's left)
POSE_NAMES = [
    'nose', 'left eye inner', 'left eye', 'left eye outer', 'right eye inner', 'right eye',
    'right eye outer', 'left ear', 'right ear', 'mouth left', 'mouth right',
    'left shoulder', 'right shoulder', 'left elbow', 'right elbow', 'left wrist', 'right wrist',
    'left pinky', 'right pinky', 'left index', 'right index', 'left thumb', 'right thumb',
    'left hip', 'right hip', 'left knee', 'right knee', 'left ankle', 'right ankle',
    'left heel', 'right heel', 'left foot index', 'right foot index',
]
# Lines drawn between pose points (upper body only) to make a stick figure
POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21),
              (16, 18), (16, 20), (16, 22), (9, 10), (0, 2), (0, 5), (2, 7), (5, 8)]
# Lines between the 21 hand points: wrist (0) to each finger, then along it
HAND_LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]


def load_sample(path=SAMPLE):
    """One record: a (frames, 1662) float32 array."""
    return np.load(path).astype(np.float32)


def pose(frames):
    """(frames, 33, 4): x, y, z, visibility of each pose point."""
    return frames[:, :POSE_POINTS * POSE_VALUES].reshape(len(frames), POSE_POINTS, POSE_VALUES)


def hand(frames, side):
    """(frames, 21, 3): x, y, z of the 'left' or 'right' hand's points."""
    start = LEFT_HAND_START if side == 'left' else RIGHT_HAND_START
    return frames[:, start:start + HAND_POINTS * XYZ].reshape(len(frames), HAND_POINTS, XYZ)


def face(frames):
    """(frames, 468, 3): x, y, z of the face mesh points."""
    return frames[:, FACE_START:LEFT_HAND_START].reshape(len(frames), -1, XYZ)


def hand_found(frames, side):
    """(frames,) bool: MediaPipe found that hand (it stores all zeros when not)."""
    return (hand(frames, side) != 0).any(axis=(1, 2))


def draw_frame(ax, frame, title='', faded=False, mark_hidden=False, bottom=1.0):
    """Stick figure of one frame in image coordinates (y grows downward,
    like the video). Points MediaPipe did not detect (all zeros) are skipped.
    mark_hidden=True circles pose points whose visibility is under 0.5.
    bottom > 1 shows points MediaPipe placed below the image; the dashed
    box is the image itself."""
    f = frame[None]
    p = pose(f)[0]
    alpha = 0.3 if faded else 1.0
    detected = (p[:, :3] != 0).any(1)
    for a, b in POSE_LINES:
        if detected[a] and detected[b]:
            ax.plot(p[[a, b], 0], p[[a, b], 1], '-', color='tab:blue', alpha=alpha, lw=2)
    upper = [i for i in range(23) if detected[i]]
    ax.plot(p[upper, 0], p[upper, 1], 'o', color='tab:blue', alpha=alpha, ms=4)
    if mark_hidden:
        hidden = [i for i in range(23) if detected[i] and p[i, 3] < 0.5]
        ax.plot(p[hidden, 0], p[hidden, 1], 'o', mfc='none', mec='red', ms=12, mew=2,
                label='visibility < 0.5')
    for side, color in (('left', 'tab:green'), ('right', 'tab:orange')):
        h = hand(f, side)[0]
        if (h != 0).any():
            for a, b in HAND_LINES:
                ax.plot(h[[a, b], 0], h[[a, b], 1], '-', color=color, alpha=alpha, lw=1)
            ax.plot(h[:, 0], h[:, 1], '.', color=color, alpha=alpha, label=f'{side} hand')
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], '--', color='gray', lw=1)  # the image
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(bottom, -0.05)  # image y grows downward
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x (fraction of image width)')
    ax.set_ylabel('y (fraction of image height)')


def save(fig, name):
    """Save a figure to out/<name>.png and say where."""
    OUT.mkdir(exist_ok=True)
    path = OUT / f'{name}.png'
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f'\nPicture saved: {path.relative_to(PROJECT)}')
