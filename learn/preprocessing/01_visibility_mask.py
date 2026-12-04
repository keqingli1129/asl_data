"""Lesson 01: visibility mask (setting VISIBILITY_MASK, function mask_hidden_pose).

Problem: MediaPipe's pose model always returns all 33 body points, even
ones outside the image. For an arm it cannot see, it GUESSES, and the guess
can be far off (even below the image, y > 1). Training on guesses teaches
the model noise.

Fix: every pose point comes with a visibility score (0-1). Points under 0.5
are treated as not detected: x, y, z set to 0, the same as MediaPipe's own
"missing". One exception: a wrist and its pose finger points are kept while
that hand is found, because the hand itself proves where the wrist is.

    uv run python learn/preprocessing/01_visibility_mask.py
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from common import POSE_NAMES, draw_frame, hand_found, load_sample, pose, save

from asl_data.sign_detect import mask_hidden_pose

MIN_VISIBILITY = 0.5
# Each side's pose wrist and pose finger points (pinky, index, thumb)
HAND_POSE_POINTS = {'left': [15, 17, 19, 21], 'right': [16, 18, 20, 22]}


def mask_hidden_pose_numpy(frames):
    """The idea in plain numpy. frames: (n_frames, 1662). Returns a copy."""
    out = frames.copy()
    p = out[:, :132].reshape(len(out), 33, 4)  # a view: writing to p writes to out
    hidden = p[:, :, 3] < MIN_VISIBILITY  # (n_frames, 33)
    for side, points in HAND_POSE_POINTS.items():
        found = hand_found(frames, side)  # (n_frames,)
        hidden[:, points] &= ~found[:, None]  # keep these while the hand is found
    p[:, :, :3][hidden] = 0  # x, y, z -> 0; visibility stays
    return out


frames = load_sample()
masked = mask_hidden_pose_numpy(frames)

# 1. Same result as the project's function?
project = mask_hidden_pose(torch.from_numpy(frames)).numpy()
print(f'numpy version matches the project\'s mask_hidden_pose: {np.allclose(masked, project)}')

# 2. How much was removed (upper body, points 0-22: the model does not use the legs)
before, after = pose(frames), pose(masked)
was_detected = (before[:, :23, :3] != 0).any(-1)
now_detected = (after[:, :23, :3] != 0).any(-1)
removed = was_detected & ~now_detected
print(f'\nUpper-body pose points removed: {removed.sum()} of {was_detected.sum()} '
      f'({removed.sum() / was_detected.sum():.0%}) point-frames')
print('\nPer point, the frames where it was removed (upper body):')
for i in range(23):
    if removed[:, i].any():
        print(f'  {POSE_NAMES[i]:16s} {removed[:, i].sum():3d} of {len(frames)} frames '
              f'(median visibility {np.median(before[:, i, 3]):.2f})')

# 3. The exception: right wrist kept while the right hand is found
right = hand_found(frames, 'right')
low = before[:, 16, 3] < MIN_VISIBILITY
print(f'\nRight wrist has visibility < {MIN_VISIBILITY} in {low.sum()} frames.')
print(f'  In {(low & right).sum()} of them the right hand was found -> wrist KEPT (the hand shows where it is)')
print(f'  In {(low & ~right).sum()} of them it was not -> wrist removed')

# 4. Picture: one frame before and after, and the guessed point over time
t = 50
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
draw_frame(axes[0], frames[t], f'Frame {t} BEFORE (red = visibility < 0.5)', mark_hidden=True, bottom=1.5)
axes[0].legend(loc='upper left')
draw_frame(axes[1], masked[t], f'Frame {t} AFTER: guessed points gone', bottom=1.5)
axes[1].legend(loc='upper left')
axes[2].plot(before[:, 15, 1], label='left wrist y as stored (visibility < 0.5 in every frame)')
axes[2].axhline(1.0, color='gray', ls='--', lw=1)
axes[2].text(1, 1.01, 'bottom edge of the image', color='gray', va='bottom')
axes[2].set_xlabel('frame')
axes[2].set_ylabel('y (fraction of image height)')
axes[2].set_title('Left wrist: below the image (y > 1) = a guess')
axes[2].set_ylim(1.5, -0.05)
axes[2].legend(loc='lower left')
save(fig, '01_visibility_mask')
