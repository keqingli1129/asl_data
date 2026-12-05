"""Reference map: the number of every keypoint, drawn on frame 50 of the sample.

Picture 1 (keypoint_numbers.png): the 33 pose points (whole body, to scale,
guesses below the image included), a zoom on the crowded head, and the
21 points of a hand.
Picture 2 (keypoint_numbers_face.png): all 468 face mesh points.

Where a point's numbers sit in the 1662 columns of a frame:
    pose point i        columns 4*i .. 4*i+3      (x, y, z, visibility)
    face point j        columns 132 + 3*j ..      (x, y, z)
    left hand point k   columns 1536 + 3*k ..     (x, y, z)
    right hand point k  columns 1599 + 3*k ..     (x, y, z)

    uv run python learn/preprocessing/keypoint_numbers.py
"""
import matplotlib.pyplot as plt
import numpy as np
from common import HAND_LINES, POSE_NAMES, face, hand, load_sample, pose, save

# Lines between pose points, whole body (common.POSE_LINES is upper body only)
BODY_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21),
              (17, 19), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (27, 29), (27, 31), (29, 31), (24, 26), (26, 28), (28, 30),
              (28, 32), (30, 32), (9, 10), (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5),
              (5, 6), (6, 8)]
HAND_NAMES = {0: 'wrist', 4: 'thumb tip', 8: 'index tip', 12: 'middle tip', 16: 'ring tip',
              20: 'pinky tip'}
FINGERS = ('0 wrist\n1-4 thumb\n5-8 index\n9-12 middle\n13-16 ring\n17-20 pinky\n'
           '(each finger: base -> tip)')
# Where a pose number goes next to its point, when the default would overlap a neighbour
POSE_OFFSET = {18: (-16, 4), 19: (-16, -2)}

t = 50
frames = load_sample()
p = pose(frames)[t]
# The hand is curled up in frame 50, so draw it from the frame where it is most open
# (fingertips farthest from the wrist)
hands = hand(frames, 'right')
spread = np.linalg.norm(hands[:, [4, 8, 12, 16, 20], :2] - hands[:, [0], :2], axis=-1).mean(1)
t_hand = int(spread.argmax())
h = hands[t_hand]
seen = p[:, 3] >= 0.5


def image_box(ax):
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], '--', color='gray', lw=1)


def pose_lines(ax, points):
    for a, b in BODY_LINES:
        if a in points and b in points:
            ax.plot(p[[a, b], 0], p[[a, b], 1], '-', color='lightsteelblue', lw=1.5, zorder=1)


fig, axes = plt.subplots(1, 3, figsize=(22, 11), gridspec_kw={'width_ratios': [1.1, 1, 1]})

# 1. All 33 pose points, to scale
ax = axes[0]
image_box(ax)
pose_lines(ax, range(33))
ax.scatter(p[seen, 0], p[seen, 1], s=25, color='tab:blue', zorder=2, label='visibility ≥ 0.5')
ax.scatter(p[~seen, 0], p[~seen, 1], s=25, color='tab:red', zorder=2, label='visibility < 0.5 (guess)')
for i in range(11, 33):  # head points 0-10 are numbered in the zoom
    ax.annotate(str(i), p[i, :2], xytext=POSE_OFFSET.get(i, (5, -2)), textcoords='offset points',
                fontsize=9)
ax.text(0.53, 0.18, '0-10:\nsee zoom', ha='center', fontsize=9, color='gray')
ax.text(1.02, 0.02, 'image', color='gray', fontsize=9)
ax.set_xlim(-0.1, 1.15)
ax.set_ylim(2.85, -0.1)
ax.set_aspect('equal')
ax.set_title(f'Pose: 33 points (frame {t}), columns 4·i … 4·i+3')
ax.set_xlabel('x (fraction of image width)')
ax.set_ylabel('y (fraction of image height)')
ax.legend(loc='center left', bbox_to_anchor=(0, 0.33), fontsize=9)

# 2. Zoom on the head and the right hand's pose points
ax = axes[1]
zoom = list(range(11)) + [12, 16, 18, 20, 22]
pose_lines(ax, zoom)
ax.scatter(p[zoom, 0], p[zoom, 1], s=30, color='tab:blue', zorder=2)
for i in zoom:
    ax.annotate(str(i), p[i, :2], xytext=(4, 4), textcoords='offset points', fontsize=10)
ax.text(0.98, 0.02, '\n'.join(f'{i:2d}  {POSE_NAMES[i]}' for i in zoom), transform=ax.transAxes,
        ha='right', va='bottom', family='monospace', fontsize=9,
        bbox={'facecolor': 'white', 'edgecolor': 'lightgray'})
ax.set_xlim(0.25, 0.85)
ax.set_ylim(0.63, 0.24)
ax.set_aspect('equal')
ax.set_title('Pose, zoomed: head (0-10) and right-hand pose points (16-22)')
ax.set_xlabel('x')
ax.set_ylabel('y')

# 3. The 21 hand points (right hand; the left hand uses the same numbers)
ax = axes[2]
for a, b in HAND_LINES:
    ax.plot(h[[a, b], 0], h[[a, b], 1], '-', color='navajowhite', lw=2, zorder=1)
ax.scatter(h[:, 0], h[:, 1], s=40, color='tab:orange', zorder=2)
for k in range(21):
    label = f'{k} {HAND_NAMES[k]}' if k in HAND_NAMES else str(k)
    ax.annotate(label, h[k, :2], xytext=(5, 3), textcoords='offset points', fontsize=10)
ax.text(0.98, 0.02, FINGERS, transform=ax.transAxes, ha='right', va='bottom', family='monospace',
        fontsize=9, bbox={'facecolor': 'white', 'edgecolor': 'lightgray'})
pad = 0.03
ax.set_xlim(h[:, 0].min() - pad, h[:, 0].max() + 0.08)
ax.set_ylim(h[:, 1].max() + pad, h[:, 1].min() - pad)
ax.set_aspect('equal')
ax.set_title(f'Hand: 21 points (right hand, frame {t_hand}; same numbers for both hands)\n'
             'left columns 1536 + 3·k …, right columns 1599 + 3·k …')
ax.set_xlabel('x')
ax.set_ylabel('y')
save(fig, 'keypoint_numbers')

# 4. All 468 face points
f = face(frames)[t]
fig, ax = plt.subplots(figsize=(16, 18))
ax.scatter(f[:, 0], f[:, 1], s=4, color='tab:purple')
for j in range(len(f)):
    ax.annotate(str(j), f[j, :2], xytext=(1, 1), textcoords='offset points', fontsize=5.5)
pad = 0.01
ax.set_xlim(f[:, 0].min() - pad, f[:, 0].max() + pad)
ax.set_ylim(f[:, 1].max() + pad, f[:, 1].min() - pad)
ax.set_aspect('equal')
ax.set_title(f'Face mesh: 468 points (frame {t}), columns 132 + 3·j …  (zoom in to read the numbers)')
ax.set_xlabel('x')
ax.set_ylabel('y')
save(fig, 'keypoint_numbers_face')
