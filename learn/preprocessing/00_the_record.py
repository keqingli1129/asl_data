"""Lesson 00: what one keypoint record is.

Every method in this guide changes these numbers, so look at them first.

    uv run python learn/preprocessing/00_the_record.py
"""
import matplotlib.pyplot as plt
import numpy as np
from common import (
    POSE_NAMES,
    SAMPLE,
    draw_frame,
    face,
    hand,
    hand_found,
    load_sample,
    pose,
    save,
)

frames = load_sample()
print(f'Record: {SAMPLE.name} of the sign APPLE')
print(f'Shape: {frames.shape}  ->  {frames.shape[0]} video frames, {frames.shape[1]} numbers per frame')

# 1. The 1662 numbers of one frame, in four blocks
print('\nOne frame = four blocks of numbers:')
print('  pose        33 points x (x, y, z, visibility) =  132   columns    0-131')
print('  face       468 points x (x, y, z)             = 1404   columns  132-1535')
print('  left hand   21 points x (x, y, z)             =   63   columns 1536-1598')
print('  right hand  21 points x (x, y, z)             =   63   columns 1599-1661')
print('                                                  ----')
print('                                                  1662')

# 2. What the numbers mean, for a few points of one frame
t = 50
print(f'\nFrame {t}, a few pose points:')
print(f'  {"point":16s} {"x":>6s} {"y":>6s} {"z":>7s} {"visibility":>10s}')
for i in (0, 11, 12, 13, 14, 15, 16):
    x, y, z, v = pose(frames)[t, i]
    print(f'  {POSE_NAMES[i]:16s} {x:6.3f} {y:6.3f} {z:7.3f} {v:10.2f}')
print('  x, y: fractions of the image width and height (0 = left/top edge, 1 = right/bottom)')
print('  z:    depth in the same unit as x (1 = image width), smaller = closer to the camera;')
print('        measured from the hips (pose) or the wrist (hand). Only an estimate: pose z can be far off.')
print('  visibility: how sure MediaPipe is the point is really in view (0-1)')
print('  The person\'s LEFT shoulder has the LARGER x: the camera faces them (see asl-mirror-demo).')

# 3. Missing = all zeros
print('\nWhen MediaPipe does not find something, it stores all zeros:')
for side in ('left', 'right'):
    found = hand_found(frames, side)
    print(f'  {side:5s} hand found in {found.sum():3d} of {len(frames)} frames')
right = hand_found(frames, 'right')
print('  right hand, frame by frame (# found, . missing):')
print('  ' + ''.join('#' if f else '.' for f in right))
print('  The signer rests at the start and the end, with the hand out of view or undetected.')
print(f'  Face found in {(face(frames) != 0).any(axis=(1, 2)).sum()} of {len(frames)} frames')

# 4. A picture: a frame from the middle of the signing, drawn as a stick figure
t = int(np.flatnonzero(right)[len(np.flatnonzero(right)) // 2])
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
draw_frame(axes[0], frames[t], f'Frame {t}: pose (blue) and right hand (orange)')
axes[0].legend(loc='lower right')
x_right = hand(frames, 'right')[:, 0, 0]  # right wrist x, from the hand points
axes[1].plot(np.where(right, x_right, np.nan), label='right-hand wrist x')
axes[1].plot(np.where(right, hand(frames, 'right')[:, 0, 1], np.nan), label='right-hand wrist y')
axes[1].set_xlabel('frame')
axes[1].set_ylabel('value (fraction of image)')
axes[1].set_title('One point over time (gaps = hand not found)')
axes[1].legend()
save(fig, '00_the_record')

# 5. Where the body sits in the image: frame 50, top to bottom
t = 50
p = pose(frames)[t]
fig, ax = plt.subplots(figsize=(8, 10))
draw_frame(ax, frames[t], f'Frame {t}: where the body sits in the image (y grows downward)',
           mark_hidden=True, bottom=1.6)
ax.plot(p[[23, 24], 0], p[[23, 24], 1], 's', color='red', ms=8, label='hips (guessed)')
ax.axhline(0.5, color='gray', ls=':', lw=1)
ax.text(1.07, 0.49, 'middle  y = 0.5', color='gray', va='bottom')
ax.text(1.07, 1.01, 'bottom edge  y = 1.0', color='gray', va='top')
ax.text(1.07, 0.0, 'top edge  y = 0.0', color='gray', va='center')
for i, name in ((0, 'nose'), (12, 'shoulders'), (14, 'right elbow'), (13, 'left elbow'),
                (23, 'hips: below the image')):
    ax.text(1.07, p[i, 1], f'{name}  y = {p[i, 1]:.2f}  (vis {p[i, 3]:.2f})', va='center')
    ax.plot([p[i, 0], 1.05], [p[i, 1], p[i, 1]], ':', color='tab:blue', lw=0.8)
ax.set_xlim(-0.05, 1.75)
ax.legend(loc='lower right')
save(fig, '00_where_the_body_sits')
