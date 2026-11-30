import numpy as np
import pytest
import torch

from asl_data.augment import (
    affine_points,
    augment,
    change_speed,
    mirror_frames,
    transform_frames,
)
from asl_data.train import KeypointDataset
from asl_data.utils.face_mirror import FACE_MIRROR
from asl_data.utils.mediapipe_utils import (
    FACE_START,
    LEFT_HAND_START,
    N_KEYPOINT_VALUES,
    RIGHT_HAND_START,
)


def record(n_frames=40, seed=0, missing_left_hand=True):
    """A random record with coordinates in 0.2-0.8 and, optionally, an undetected left hand."""
    rng = np.random.default_rng(seed)
    frames = rng.uniform(0.2, 0.8, size=(n_frames, N_KEYPOINT_VALUES)).astype('float32')
    if missing_left_hand:
        frames[:, LEFT_HAND_START:RIGHT_HAND_START] = 0
    return frames


def pose_visibility(frames):
    return frames[:, :FACE_START].reshape(len(frames), 33, 4)[..., 3]


def test_identity_settings_change_nothing():
    frames = record()
    assert np.allclose(transform_frames(frames), frames)
    assert np.array_equal(change_speed(frames, 1.0), frames)


def test_shift_moves_x_and_y_only():
    points = np.array([[0.3, 0.6, 0.1]], dtype='float32')
    out = affine_points(points, angle_deg=0, scale=1.0, shift=(0.1, -0.05))
    assert np.allclose(out, [[0.4, 0.55, 0.1]])


def test_rotation_turns_about_the_image_center():
    # 90 degrees maps (center + (0.2, 0)) to (center + (0, 0.2))
    out = affine_points(np.array([[0.7, 0.5, 0.0]], dtype='float32'), angle_deg=90, scale=1.0, shift=(0, 0))
    assert np.allclose(out, [[0.5, 0.7, 0.0]], atol=1e-6)


def test_scale_keeps_the_center_and_scales_distances_and_depth():
    points = np.array([[0.5, 0.5, 0.2], [0.7, 0.5, 0.4]], dtype='float32')
    out = affine_points(points, angle_deg=0, scale=1.5, shift=(0, 0))
    assert np.allclose(out[0], [0.5, 0.5, 0.3])  # center stays put, z scaled
    assert np.linalg.norm(out[1, :2] - out[0, :2]) == pytest.approx(0.3)


def test_shape_preserving_changes_keep_relative_positions():
    """Rotation, scale and shift change no angle between points: the hand keeps its shape."""
    frames = record(missing_left_hand=False)
    out = transform_frames(frames, angle_deg=8, scale=1.07, shift=(0.03, -0.02))
    hand = frames[:, RIGHT_HAND_START:].reshape(len(frames), 21, 3)[..., :2]
    new_hand = out[:, RIGHT_HAND_START:].reshape(len(frames), 21, 3)[..., :2]
    ratio = np.linalg.norm(new_hand[:, 5] - new_hand[:, 0], axis=-1) / np.linalg.norm(hand[:, 5] - hand[:, 0], axis=-1)
    assert np.allclose(ratio, 1.07, atol=1e-4)


def test_undetected_points_stay_zero_and_visibility_is_unchanged():
    frames = record()
    out = transform_frames(frames, angle_deg=10, scale=1.1, shift=(0.05, 0.05))
    assert not out[:, LEFT_HAND_START:RIGHT_HAND_START].any()
    assert np.array_equal(pose_visibility(out), pose_visibility(frames))
    assert not np.allclose(out[:, RIGHT_HAND_START:], frames[:, RIGHT_HAND_START:])


@pytest.mark.parametrize(('factor', 'expected'), [(1.25, 32), (0.8, 50), (100.0, 1)])
def test_change_speed_resamples_in_order(factor, expected):
    frames = np.arange(40, dtype='float32')[:, None] * np.ones((1, N_KEYPOINT_VALUES), dtype='float32')
    out = change_speed(frames, factor)
    assert len(out) == expected
    order = out[:, 0]
    assert order[0] == 0 and np.all(np.diff(order) >= 0)  # starts at frame 0, never goes back
    if expected > 1:
        assert order[-1] == 39  # still ends at the last frame


def test_augment_stays_within_limits():
    frames = record()
    for seed in range(50):
        out = augment(frames, np.random.default_rng(seed))
        assert out.shape[1] == N_KEYPOINT_VALUES
        assert round(40 / 1.2) <= len(out) <= round(40 / 0.8)
        # The undetected hand stays empty: the left one, or the right one if mirrored
        left, right = out[:, LEFT_HAND_START:RIGHT_HAND_START], out[:, RIGHT_HAND_START:]
        assert left.any() != right.any()
        # Every detected coordinate stays near its original 0.2-0.8 range
        hand = right if right.any() else left
        xy = hand.reshape(len(out), 21, 3)[..., :2]
        assert xy.min() > 0.0 and xy.max() < 1.0


def test_dataset_augments_training_records_only(tmp_path):
    path = tmp_path / '0.npy'
    np.save(path, record())
    torch.manual_seed(0)
    train = KeypointDataset([str(path)], [7], augment=True)
    test = KeypointDataset([str(path)], [7], augment=False)

    first, label = train[0]
    second, _ = train[0]
    assert label == 7
    assert first.shape != second.shape or not np.allclose(first, second)  # new change every load
    assert np.array_equal(test[0][0], np.load(path))  # test records are untouched


def pose_point(frames, i):
    return frames[:, i * 4:i * 4 + 4]  # x, y, z, visibility


def face_point(frames, i):
    return frames[:, FACE_START + i * 3:FACE_START + i * 3 + 3]


def test_mirror_flips_x_and_swaps_pose_sides():
    frames = record()
    out = mirror_frames(frames)
    # Left wrist (15) becomes the right wrist (16): x flipped, y, z and visibility kept
    left_wrist = pose_point(frames, 15)
    assert np.allclose(pose_point(out, 16), np.column_stack([1 - left_wrist[:, 0], left_wrist[:, 1:]]))
    # The nose (0) is on the center line: it stays point 0
    nose = pose_point(frames, 0)
    assert np.allclose(pose_point(out, 0)[:, 0], 1 - nose[:, 0])


def test_mirror_swaps_the_hands():
    frames = record(missing_left_hand=True)
    out = mirror_frames(frames)
    old_right = frames[:, RIGHT_HAND_START:].reshape(len(frames), 21, 3)
    new_left = out[:, LEFT_HAND_START:RIGHT_HAND_START].reshape(len(frames), 21, 3)
    assert np.allclose(new_left[..., 0], 1 - old_right[..., 0])
    assert np.allclose(new_left[..., 1:], old_right[..., 1:])
    assert not out[:, RIGHT_HAND_START:].any()  # the missing hand is now the right one


def test_mirror_swaps_face_sides():
    frames = record()
    out = mirror_frames(frames)
    for point, partner in [(33, 263), (61, 291), (1, 1)]:  # eye corner, mouth corner, nose tip
        old = face_point(frames, point)
        assert np.allclose(face_point(out, partner), np.column_stack([1 - old[:, 0], old[:, 1:]]))


def test_mirroring_twice_gives_back_the_record():
    frames = record()
    assert np.allclose(mirror_frames(mirror_frames(frames)), frames, atol=1e-6)


def test_face_mirror_map_matches_mediapipe_regions():
    from mediapipe.python.solutions import face_mesh_connections as fm

    def points(connections):
        return {p for edge in connections for p in edge}

    assert sorted(FACE_MIRROR) == list(range(468))
    assert all(FACE_MIRROR[FACE_MIRROR[i]] == i for i in range(468))
    for region, other in [('LEFT_EYE', 'RIGHT_EYE'), ('LEFT_EYEBROW', 'RIGHT_EYEBROW'),
                          ('LIPS', 'LIPS'), ('NOSE', 'NOSE'), ('FACE_OVAL', 'FACE_OVAL')]:
        mirrored = {FACE_MIRROR[p] for p in points(getattr(fm, f'FACEMESH_{region}'))}
        assert mirrored == points(getattr(fm, f'FACEMESH_{other}')), region


@pytest.mark.parametrize(('mirror_prob', 'low', 'high'), [(0.0, 0, 0), (1.0, 200, 200), (0.5, 80, 120)])
def test_augment_mirrors_with_the_given_probability(mirror_prob, low, high):
    frames = record(missing_left_hand=True)
    mirrored = sum(
        augment(frames, np.random.default_rng(seed), mirror_prob=mirror_prob)[:, LEFT_HAND_START:RIGHT_HAND_START].any()
        for seed in range(200))
    assert low <= mirrored <= high
