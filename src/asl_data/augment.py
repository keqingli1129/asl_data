"""Random changes to keypoint records, applied each time a training record is loaded.

With a median of about 31 videos per word, the model can learn each training
video exactly. Changing every video slightly each epoch (where the signer
stands, how large they appear, a small camera tilt, how fast they sign) means
no two epochs see the same numbers, so the model has to learn what the sign
looks like rather than what one video looks like.

Mirroring a record turns it into the same sign made by a left-handed signer
(a left-handed signer's sign is the mirror image of a right-handed one's),
so every word is also seen signed with the other hand.

Signer augmentation (augment(signer=True)) imitates the ways people differ
that the changes above do not: arm and hand proportions, signing faster in
one part of a sign and slower in another, and a camera that skips frames.

Hand blanking (augment(blank=True)) erases one hand for a stretch of the
video, as when MediaPipe loses it, so the model cannot rely on seeing
every frame of both hands.

Works on whole extract_keypoints() frames (1662 values, layout in
mediapipe_utils). MediaPipe stores x and y as fractions of the image width and
height (0-1), z on roughly the same scale as x, and all zeros for a point it
did not detect. Undetected points stay zero.
"""

from __future__ import annotations

import numpy as np

from asl_data.utils.face_mirror import FACE_MIRROR
from asl_data.utils.mediapipe_utils import (
    FACE_START,
    HAND_POINTS,
    LEFT_HAND_START,
    N_KEYPOINT_VALUES,
    POSE_POINTS,
    POSE_VALUES,
    RIGHT_HAND_START,
    XYZ,
)

# Default strengths: each record gets a random value up to these limits
MAX_ROTATION_DEG = 10.0  # camera tilt, either direction
SCALE_RANGE = (0.9, 1.1)  # signer appears up to 10% smaller or larger
MAX_SHIFT = 0.05  # move up to 5% of the image width / height
SPEED_RANGE = (0.8, 1.2)  # play up to 20% slower or faster
MIRROR_PROBABILITY = 0.5  # share of records turned into the left-handed version
# Signer augmentation
ARM_RANGE = (0.8, 1.2)  # upper arm and forearm each up to 20% shorter or longer
HAND_SIZE_RANGE = (0.8, 1.2)  # hands up to 20% smaller or larger
MAX_TIME_WARP = 0.25  # a moment of the sign comes up to 25% of the video earlier or later
MAX_FRAME_DROP = 0.1  # up to 10% of the frames skipped
# Hand blanking
BLANK_PROBABILITY = 0.3  # share of records that lose one hand for a while
BLANK_SPAN = (0.2, 0.5)  # the hand is gone for 20-50% of the video

IMAGE_CENTER = np.array([0.5, 0.5], dtype=np.float32)


# Frame columns holding the x of every point (pose points have 4 values, the
# face and hand points 3); y and z follow each x. Pose visibility is excluded.
X_COLUMNS = np.concatenate([
    np.arange(POSE_POINTS) * POSE_VALUES,
    np.arange(FACE_START, N_KEYPOINT_VALUES, XYZ),
])


# MediaPipe pose points that swap when mirrored (left, right): eyes, ears,
# mouth corners, shoulders, elbows, wrists, fingers, hips, knees, ankles,
# heels, feet. The nose (0) is on the center line and stays.
POSE_MIRROR_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                     (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32))


def _mirror_columns():
    """For each frame column, the column whose value it takes in the mirrored
    record: each pose and face point takes its partner's values, and the left
    and right hands trade places."""
    source = np.arange(N_KEYPOINT_VALUES)
    pose_partner = list(range(POSE_POINTS))
    for left, right in POSE_MIRROR_PAIRS:
        pose_partner[left], pose_partner[right] = right, left
    for point, partner in enumerate(pose_partner):
        source[point * POSE_VALUES:(point + 1) * POSE_VALUES] = np.arange(POSE_VALUES) + partner * POSE_VALUES
    for point, partner in enumerate(FACE_MIRROR):
        start = FACE_START + point * XYZ
        source[start:start + XYZ] = np.arange(XYZ) + FACE_START + partner * XYZ
    hand_values = HAND_POINTS * XYZ
    source[LEFT_HAND_START:RIGHT_HAND_START] = np.arange(hand_values) + RIGHT_HAND_START
    source[RIGHT_HAND_START:] = np.arange(hand_values) + LEFT_HAND_START
    return source


MIRROR_COLUMNS = _mirror_columns()


def _affine(x, y, z, angle_deg, scale, shift):
    """Rotate (about the image center), scale and shift coordinate arrays.

    x and y are rotated and scaled about the image center, then shifted; z is
    scaled by the same factor so depth stays in proportion. Points whose x, y
    and z are all zero (not detected) stay zero. Returns new (x, y, z) arrays.
    """
    missing = (x == 0) & (y == 0) & (z == 0)
    a = np.deg2rad(angle_deg)
    cos, sin = np.float32(np.cos(a) * scale), np.float32(np.sin(a) * scale)
    cx, cy = IMAGE_CENTER
    dx, dy = x - cx, y - cy
    new_x = cos * dx - sin * dy + (cx + np.float32(shift[0]))
    new_y = sin * dx + cos * dy + (cy + np.float32(shift[1]))
    new_z = z * np.float32(scale)
    for values in (new_x, new_y, new_z):
        values[missing] = 0
    return new_x, new_y, new_z


def affine_points(points, angle_deg, scale, shift):
    """_affine for points of shape (..., 3). Returns a new array."""
    points = np.asarray(points, dtype=np.float32)
    return np.stack(_affine(points[..., 0], points[..., 1], points[..., 2], angle_deg, scale, shift), axis=-1)


def transform_frames(frames, angle_deg=0.0, scale=1.0, shift=(0.0, 0.0)):
    """Apply one rotation / scale / shift to every point of every frame of a
    (frames, 1662) record. Pose visibility values are left unchanged."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.shape[-1] != N_KEYPOINT_VALUES:
        raise ValueError(f'expected {N_KEYPOINT_VALUES} values per frame, got {frames.shape[-1]}')
    out = frames.copy()
    x, y, z = _affine(frames[:, X_COLUMNS], frames[:, X_COLUMNS + 1], frames[:, X_COLUMNS + 2],
                      angle_deg, scale, shift)
    out[:, X_COLUMNS], out[:, X_COLUMNS + 1], out[:, X_COLUMNS + 2] = x, y, z
    return out


def mirror_frames(frames):
    """The record as if filmed in a mirror: the same sign made with the other
    hand. x becomes 1 - x for every point, and left and right trade places
    (hands, pose points, face points), so the person's left side is still
    labeled left. Undetected points stay zero."""
    out = np.asarray(frames, dtype=np.float32)[:, MIRROR_COLUMNS]  # copies
    x, y, z = out[:, X_COLUMNS], out[:, X_COLUMNS + 1], out[:, X_COLUMNS + 2]
    missing = (x == 0) & (y == 0) & (z == 0)
    out[:, X_COLUMNS] = np.where(missing, 0, 1 - x)
    return out


# Each arm in MediaPipe's numbering: pose shoulder, elbow, wrist, the pose's
# own finger points (pinky, index, thumb), and where that hand's 21 points
# start in the frame. MediaPipe's left hand is the one at pose wrist 15.
ARMS = ((11, 13, 15, (17, 19, 21), LEFT_HAND_START),
        (12, 14, 16, (18, 20, 22), RIGHT_HAND_START))


def _pose_xy(frames, point):
    return frames[:, point * POSE_VALUES:point * POSE_VALUES + 2]


def change_proportions(frames, upper_arm=1.0, forearm=1.0, hand_size=1.0):
    """The record as signed by someone with longer or shorter arms and larger
    or smaller hands, frame by frame.

    Each elbow moves along its shoulder-to-elbow line (upper_arm times as
    far from the shoulder), each wrist along its elbow-to-wrist line
    (forearm times as far from the elbow), and the hand follows its wrist.
    Both hands (the 21 hand points and the pose's finger points) are scaled
    by hand_size about their wrist. Only x and y change, plus the hand
    points' z, which is measured from the wrist. Shoulders, face and body
    stay. An arm is left alone in frames where its shoulder, elbow or wrist
    was not detected; undetected points stay zero.
    """
    frames = np.asarray(frames, dtype=np.float32)
    out = frames.copy()
    n = len(frames)
    for shoulder, elbow, wrist, fingers, hand_start in ARMS:
        s, e, w = (_pose_xy(frames, p) for p in (shoulder, elbow, wrist))
        ok = (s.any(1) & e.any(1) & w.any(1))[:, None]
        new_e = np.where(ok, s + (e - s) * upper_arm, e)
        new_w = np.where(ok, new_e + (w - e) * forearm, w)
        _pose_xy(out, elbow)[:] = new_e
        _pose_xy(out, wrist)[:] = new_w
        for finger in fingers:
            f = _pose_xy(frames, finger)
            _pose_xy(out, finger)[:] = np.where(ok & f.any(1, keepdims=True), new_w + (f - w) * hand_size, f)
        hand = frames[:, hand_start:hand_start + HAND_POINTS * XYZ].reshape(n, HAND_POINTS, XYZ)
        found = hand.any(axis=(1, 2))[:, None, None]
        wrist_point = hand[:, :1]
        new_hand = (hand - wrist_point) * hand_size + wrist_point
        new_hand[..., :2] += (new_w - w)[:, None]
        out[:, hand_start:hand_start + HAND_POINTS * XYZ] = np.where(found, new_hand, hand).reshape(n, -1)
    return out


def warp_time(frames, knot, shift):
    """Sign one part faster and the other slower, keeping the frame count:
    the moment at fraction knot of the video is moved to knot + shift, and
    the frames before and after it are stretched or squeezed evenly. The
    first and last frames stay; the order never goes back."""
    n = len(frames)
    t = np.linspace(0, 1, n)
    source = np.interp(t, [0, knot + shift, 1], [0, knot, 1])
    return frames[np.round(source * (n - 1)).astype(int)]


def drop_frames(frames, rng, share):
    """Remove a random share of the frames, as a camera that skips frames
    would, keeping their order and at least one frame."""
    n = len(frames)
    n_drop = min(round(n * share), n - 1)
    if n_drop <= 0:
        return frames
    return frames[np.sort(rng.choice(n, n - n_drop, replace=False))]


def blank_hand(frames, rng, share):
    """Erase one hand, chosen at random, for one stretch of round(share *
    frames) frames at a random place in the video, as when MediaPipe loses
    it. The arm (pose points) and the other hand stay, as they would."""
    n = len(frames)
    span = min(round(n * share), n)
    if span <= 0:
        return frames
    out = np.array(frames, dtype=np.float32)  # copies
    start = rng.integers(0, n - span + 1)
    hand = (LEFT_HAND_START, RIGHT_HAND_START)[rng.integers(2)]
    out[start:start + span, hand:hand + HAND_POINTS * XYZ] = 0
    return out


def change_speed(frames, factor):
    """Resample a record to about len(frames) / factor frames: factor > 1 plays
    faster (fewer frames), < 1 slower (frames repeated). Keeps at least one frame."""
    n = len(frames)
    new_n = max(1, round(n / factor))
    index = np.round(np.linspace(0, n - 1, new_n)).astype(int)
    return frames[index]


def augment(frames, rng, max_rotation_deg=MAX_ROTATION_DEG, scale_range=SCALE_RANGE,
            max_shift=MAX_SHIFT, speed_range=SPEED_RANGE, mirror_prob=MIRROR_PROBABILITY, signer=False,
            blank=False, blank_prob=BLANK_PROBABILITY):
    """A randomly changed copy of a (frames, 1662) record: one random rotation,
    scale and shift for the whole video, a random playback speed, and with
    probability mirror_prob the left-handed (mirrored) version.

    signer=True also changes the timing within the sign (warp_time), skips
    some frames (drop_frames) and changes the arm and hand proportions
    (change_proportions), each by a random amount up to the limits above.

    blank=True erases one hand for part of the video (blank_hand) in a
    share blank_prob of the records."""
    if rng.random() < mirror_prob:
        frames = mirror_frames(frames)
    if signer:
        frames = warp_time(frames, rng.uniform(0.3, 0.7), rng.uniform(-MAX_TIME_WARP, MAX_TIME_WARP))
        frames = drop_frames(frames, rng, rng.uniform(0, MAX_FRAME_DROP))
        frames = change_proportions(frames, upper_arm=rng.uniform(*ARM_RANGE),
                                    forearm=rng.uniform(*ARM_RANGE), hand_size=rng.uniform(*HAND_SIZE_RANGE))
    if blank and rng.random() < blank_prob:
        frames = blank_hand(frames, rng, rng.uniform(*BLANK_SPAN))
    # Change speed first: a faster video has fewer frames left to transform
    frames = change_speed(frames, rng.uniform(*speed_range))
    return transform_frames(
        frames,
        angle_deg=rng.uniform(-max_rotation_deg, max_rotation_deg),
        scale=rng.uniform(*scale_range),
        shift=rng.uniform(-max_shift, max_shift, size=2),
    )
