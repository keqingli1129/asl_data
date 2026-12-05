# Preprocessing guide: from keypoints to model inputs

This guide walks through every way this project cleans, normalizes,
enriches and augments its MediaPipe keypoint records before the LSTM sees
them, one method per lesson. Each lesson has a script that:

1. shows the idea in about 10 lines of plain numpy,
2. checks that numpy version against the project's real function,
3. runs it on a real ASL Citizen record (the sign APPLE, `MP_Data/APPLE/10.npy`),
4. saves a picture to `learn/preprocessing/out/`.

Run a lesson from the project folder:

```
uv run python learn/preprocessing/00_the_record.py
```

## The order, and why

A record goes through four stages on its way into the model:

```
 record on disk (frames x 1662 numbers, from MediaPipe)
     │
     │  TRAINING ONLY ─ Part 4: augmentation (a new random change every time
     │                  the record is loaded; validation, test and Real_Time skip it)
     ▼
 Part 1: cleaning        fix what MediaPipe got wrong or left out
     ▼
 Part 2: normalization   put every signer on the same footing
     ▼
 Part 3: extra features  spell out things the model would otherwise have to work out
     ▼
 Part 5: standardizing and batching → the LSTM
```

Parts 1 to 3 and standardizing run inside the model (`prepare_frames` in
`src/asl_data/sign_detect.py`), so training, validation, test and
Real_Time all get exactly the same treatment. The lessons follow that order.

Augmentation (Part 4) actually runs first, on the raw record, but it is
easier to understand once you know what the later stages do, so it comes
after them here.

## Lessons

"In use" means the setting is on for the current best model
(`best_model_20261203_182525.pt`, 80.81% val, 73.82% test). "Tried, off"
means it was tested and did not help.

| # | Lesson | Setting | Status |
|---|---|---|---|
| 00 | [The record](#00-the-record) | | background |
| | **Part 1: cleaning** | | |
| 01 | [Visibility mask](#01-visibility-mask) | `VISIBILITY_MASK` | in use |
| 02 | Fill hand gaps | `FILL_HANDS` | in use |
| 03 | Trim rest frames | `TRIM_REST` | in use |
| 04 | Smoothing | `SMOOTH` | tried, off |
| | **Part 2: normalization** | | |
| 05 | Dominant hand to the right | `DOMINANT_HAND` | tried, off |
| 06 | Body normalization (and level shoulders) | `BODY_NORM` (`LEVEL_SHOULDERS`) | in use (tried, off) |
| 07 | Hand normalization | `HAND_NORM` | in use |
| | **Part 3: extra features** | | |
| 08 | Hand-to-face offsets | `HAND_FACE` | in use |
| 09 | Finger joint angles | `FINGER_ANGLES` | tried, off |
| 10 | Velocity | `VELOCITY` | in use |
| 11 | Found flags | `FOUND_FLAGS` | in use |
| | **Part 4: augmentation (training only)** | | |
| 12 | Mirror | `MIRROR` | in use |
| 13 | Time warp and frame drop | `SIGNER_AUGMENT` | in use |
| 14 | Arm and hand proportions | `SIGNER_AUGMENT` | in use |
| 15 | Hand blanking | `BLANK_HANDS`, `BLANK_PROB` | in use |
| 16 | Speed change | always on | in use |
| 17 | Rotation, scale and shift | always on | in use |
| | **Part 5: into the model** | | |
| 18 | Choosing points, and standardizing | `FEATURES` | in use |
| 19 | Padding and length bucketing | always on | in use |

Lessons 02 onward are still to be written, one at a time.

---

## 00. The record

Script: [`00_the_record.py`](00_the_record.py)

**What it is.** `asl-collect` runs MediaPipe Holistic on every frame of a
video and saves the result as one `.npy` file: an array of shape
`(frames, 1662)`. The sample has 97 frames.

**The 1662 numbers of one frame** come in four blocks:

| Block | Points | Numbers per point | Total | Columns |
|---|---|---|---|---|
| Pose (body) | 33 | x, y, z, visibility | 132 | 0–131 |
| Face mesh | 468 | x, y, z | 1404 | 132–1535 |
| Left hand | 21 | x, y, z | 63 | 1536–1598 |
| Right hand | 21 | x, y, z | 63 | 1599–1661 |

**What the numbers mean.**
- **x, y** are fractions of the image width and height: (0, 0) is the
  top-left corner and (1, 1) the bottom-right. y grows *downward*, as in
  any image.
- **z** is depth, in the same unit as x (one unit = the image width);
  smaller (more negative) means closer to the camera. It is measured from
  a reference point: the midpoint of the hips for pose, the wrist for each
  hand. It is only an estimate from a flat image: hand z is small and
  fairly steady, pose z can be far off (the sample's right wrist is at
  z ≈ −1.8, "almost two image widths in front of the hips").
- **visibility** (pose only) is how sure MediaPipe is that the point is
  really in view, from 0 to 1.
- "Left" and "right" are the *person's* sides. The camera faces the
  signer, so the person's left shoulder has the larger x (see `asl-mirror-demo`).

**Missing means all zeros.** When MediaPipe does not find a hand, it
stores 63 zeros for it. In the sample, the right hand is found in only 37
of 97 frames:

```
.................#####################################...........................................
```

The signer rests before and after the sign, with the hand down out of view.

**Three things to take from this lesson**, because the later lessons fix them:
1. Some numbers are guesses (lesson 01).
2. Hands go missing, sometimes for a few frames in the middle of a sign (lesson 02).
3. Much of a video is rest, not signing (lesson 03).

### Every keypoint

**Pose: 33 points.** Point *i* fills columns 4·*i* to 4·*i*+3 (x, y, z, visibility).
The model uses the upper body, points 0–22; the hips and legs (23–32) are almost always
out of view, so they are guesses.

| # | Pose point | Columns | | # | Pose point | Columns |
|---|---|---|---|---|---|---|
| 0 | nose | 0–3 | | 17 | left pinky | 68–71 |
| 1 | left eye inner | 4–7 | | 18 | right pinky | 72–75 |
| 2 | left eye | 8–11 | | 19 | left index | 76–79 |
| 3 | left eye outer | 12–15 | | 20 | right index | 80–83 |
| 4 | right eye inner | 16–19 | | 21 | left thumb | 84–87 |
| 5 | right eye | 20–23 | | 22 | right thumb | 88–91 |
| 6 | right eye outer | 24–27 | | 23 | left hip | 92–95 |
| 7 | left ear | 28–31 | | 24 | right hip | 96–99 |
| 8 | right ear | 32–35 | | 25 | left knee | 100–103 |
| 9 | mouth left | 36–39 | | 26 | right knee | 104–107 |
| 10 | mouth right | 40–43 | | 27 | left ankle | 108–111 |
| 11 | left shoulder | 44–47 | | 28 | right ankle | 112–115 |
| 12 | right shoulder | 48–51 | | 29 | left heel | 116–119 |
| 13 | left elbow | 52–55 | | 30 | right heel | 120–123 |
| 14 | right elbow | 56–59 | | 31 | left foot index | 124–127 |
| 15 | left wrist | 60–63 | | 32 | right foot index | 128–131 |
| 16 | right wrist | 64–67 | | | | |

**Hands: 21 points each, the same numbers for both hands.** Point *k* fills three
columns (x, y, z) starting at 1536 + 3·*k* for the left hand and 1599 + 3·*k* for the right.
Each finger runs from its base knuckle (MCP) through two middle joints (PIP, DIP) to the tip;
the thumb has CMC, MCP and IP instead.

| # | Hand point | Left columns | Right columns | | # | Hand point | Left columns | Right columns |
|---|---|---|---|---|---|---|---|---|
| 0 | wrist | 1536–1538 | 1599–1601 | | 11 | middle DIP | 1569–1571 | 1632–1634 |
| 1 | thumb base (CMC) | 1539–1541 | 1602–1604 | | 12 | middle tip | 1572–1574 | 1635–1637 |
| 2 | thumb MCP | 1542–1544 | 1605–1607 | | 13 | ring base (MCP) | 1575–1577 | 1638–1640 |
| 3 | thumb IP | 1545–1547 | 1608–1610 | | 14 | ring PIP | 1578–1580 | 1641–1643 |
| 4 | thumb tip | 1548–1550 | 1611–1613 | | 15 | ring DIP | 1581–1583 | 1644–1646 |
| 5 | index base (MCP) | 1551–1553 | 1614–1616 | | 16 | ring tip | 1584–1586 | 1647–1649 |
| 6 | index PIP | 1554–1556 | 1617–1619 | | 17 | pinky base (MCP) | 1587–1589 | 1650–1652 |
| 7 | index DIP | 1557–1559 | 1620–1622 | | 18 | pinky PIP | 1590–1592 | 1653–1655 |
| 8 | index tip | 1560–1562 | 1623–1625 | | 19 | pinky DIP | 1593–1595 | 1656–1658 |
| 9 | middle base (MCP) | 1563–1565 | 1626–1628 | | 20 | pinky tip | 1596–1598 | 1659–1661 |
| 10 | middle PIP | 1566–1568 | 1629–1631 | | | | | |

**Face mesh: 468 points.** Point *j* fills three columns (x, y, z) starting at 132 + 3·*j*.
The points have numbers but no names; MediaPipe groups some of them into regions. "Left" and
"right" are the person's sides, as for pose. The current best model uses no face points
(`FEATURES=hands_pose`); the other feature sets add the regions shown.

| Region | Points | Used by `FEATURES=` | Point numbers |
|---|---|---|---|
| Lips | 40 | hands_pose_lips, hands_pose_face, all | 0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415 |
| Left eye | 16 | hands_pose_face, all | 249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466 |
| Right eye | 16 | hands_pose_face, all | 7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246 |
| Left eyebrow | 10 | hands_pose_face, all | 276, 282, 283, 285, 293, 295, 296, 300, 334, 336 |
| Right eyebrow | 10 | hands_pose_face, all | 46, 52, 53, 55, 63, 65, 66, 70, 105, 107 |
| Nose | 24 | hands_pose_face, all | 1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 220, 275, 278, 294, 326, 327, 344, 440 |
| Face outline | 36 | all | 10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148, 149, 150, 152, 162, 172, 176, 234, 251, 284, 288, 297, 323, 332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454 |
| The rest: cheeks, forehead, chin, between regions | 316 | all | every other number from 0 to 467 |

To see where each number sits, run [`keypoint_numbers.py`](keypoint_numbers.py). It draws all 33
pose, 21 hand and 468 face points with their numbers (`out/keypoint_numbers.png` and
`out/keypoint_numbers_face.png`).

![Pose and hand keypoint numbers](out/keypoint_numbers.png)

![Face mesh keypoint numbers](out/keypoint_numbers_face.png)

---

## 01. Visibility mask

Script: [`01_visibility_mask.py`](01_visibility_mask.py) ·
Project function: `mask_hidden_pose` in `src/asl_data/sign_detect.py` ·
Setting: `VISIBILITY_MASK=1`

**The problem.** MediaPipe's pose model always returns all 33 body
points, even ones outside the image. For an arm it cannot see, it
*guesses*, and the guess can be far off. In the sample, the signer's left
wrist is stored at y ≈ 1.35 in every frame: well below the bottom edge of
the image. Its visibility is 0.05. Training on such guesses teaches the
model noise, and the noise is different for every signer and camera.

**The fix.** Every pose point comes with a visibility score. A point with
visibility under 0.5 is treated as not detected: its x, y and z become 0,
MediaPipe's own way of saying "missing". The visibility value itself stays.

**One exception.** A wrist and its pose finger points (pinky, index,
thumb) are *kept* while that hand is found, whatever their visibility.
The hand's own 21 points prove where the wrist is. In the sample, the
right wrist has low visibility in 55 frames, but in 5 of them the right
hand was found, so it is kept there.

**The idea in numpy:**

```python
MIN_VISIBILITY = 0.5
HAND_POSE_POINTS = {'left': [15, 17, 19, 21], 'right': [16, 18, 20, 22]}

def mask_hidden_pose_numpy(frames):
    out = frames.copy()
    p = out[:, :132].reshape(len(out), 33, 4)   # a view into out
    hidden = p[:, :, 3] < MIN_VISIBILITY        # (frames, 33)
    for side, points in HAND_POSE_POINTS.items():
        found = hand_found(frames, side)        # (frames,)
        hidden[:, points] &= ~found[:, None]    # keep while the hand is found
    p[:, :, :3][hidden] = 0                     # x, y, z -> 0; visibility stays
    return out
```

**What the script shows on the sample:**
- The numpy version gives exactly the same result as the project's `mask_hidden_pose`.
- 32% of the upper-body point values are removed: the whole left arm
  (always out of view) and the right arm while it rests.
- The picture: the frame before (guessed points circled in red, below the
  image) and after (gone), and the left wrist's stored y over time, always
  below the image.

**Why it is safe to remove points.** The model already has to handle
missing points: MediaPipe marks plenty itself. Masking only makes the
data honest about what was actually seen.

**Result.** Visibility masking was added together with lessons 02, 03 and
08 ("batch A"); the four together raised validation accuracy from 73.67%
to 76.49%. They were not measured one by one.
