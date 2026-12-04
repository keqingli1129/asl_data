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
print('  z:    depth, roughly on the scale of x (smaller = closer to the camera)')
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
