"""Random changes to keypoint records, applied each time a training record is loaded.

With a median of about 31 videos per word, the model can learn each training
video exactly. Changing every video slightly each epoch (where the signer
stands, how large they appear, a small camera tilt, how fast they sign) means
no two epochs see the same numbers, so the model has to learn what the sign
looks like rather than what one video looks like.

Works on whole extract_keypoints() frames (1662 values, layout in
mediapipe_utils). MediaPipe stores x and y as fractions of the image width and
height (0-1), z on roughly the same scale as x, and all zeros for a point it
did not detect. Undetected points stay zero.
"""

from __future__ import annotations

import numpy as np

from asl_data.utils.mediapipe_utils import (
    FACE_START,
    N_KEYPOINT_VALUES,
    POSE_POINTS,
    POSE_VALUES,
    XYZ,
)

# Default strengths: each record gets a random value up to these limits
MAX_ROTATION_DEG = 10.0  # camera tilt, either direction
SCALE_RANGE = (0.9, 1.1)  # signer appears up to 10% smaller or larger
MAX_SHIFT = 0.05  # move up to 5% of the image width / height
SPEED_RANGE = (0.8, 1.2)  # play up to 20% slower or faster

IMAGE_CENTER = np.array([0.5, 0.5], dtype=np.float32)


# Frame columns holding the x of every point (pose points have 4 values, the
# face and hand points 3); y and z follow each x. Pose visibility is excluded.
X_COLUMNS = np.concatenate([
    np.arange(POSE_POINTS) * POSE_VALUES,
    np.arange(FACE_START, N_KEYPOINT_VALUES, XYZ),
])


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


def change_speed(frames, factor):
    """Resample a record to about len(frames) / factor frames: factor > 1 plays
    faster (fewer frames), < 1 slower (frames repeated). Keeps at least one frame."""
    n = len(frames)
    new_n = max(1, round(n / factor))
    index = np.round(np.linspace(0, n - 1, new_n)).astype(int)
    return frames[index]


def augment(frames, rng, max_rotation_deg=MAX_ROTATION_DEG, scale_range=SCALE_RANGE,
            max_shift=MAX_SHIFT, speed_range=SPEED_RANGE):
    """A randomly changed copy of a (frames, 1662) record: one random rotation,
    scale and shift for the whole video, and a random playback speed."""
    # Change speed first: a faster video has fewer frames left to transform
    frames = change_speed(frames, rng.uniform(*speed_range))
    return transform_frames(
        frames,
        angle_deg=rng.uniform(-max_rotation_deg, max_rotation_deg),
        scale=rng.uniform(*scale_range),
        shift=rng.uniform(-max_shift, max_shift, size=2),
    )
