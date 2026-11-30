from types import SimpleNamespace

import numpy as np
import pytest
import torch

from asl_data.sign_detect import DEVICE, SignLSTM, load_trained_model, make_batch
from asl_data.utils.mediapipe_utils import (
    FACE_START,
    FEATURE_SETS,
    LEFT_HAND_START,
    N_KEYPOINT_VALUES,
    extract_keypoints,
    feature_indices,
)

SMALL = {'lstm_sizes': (8, 8, 8), 'dense_sizes': (8,)}


def fake_results():
    """A MediaPipe-like result whose every value names where it came from:
    part * 10000 + point * 10 + coordinate (x=0, y=1, z=2, visibility=3)."""
    def points(part, n):
        return SimpleNamespace(landmark=[
            SimpleNamespace(x=part * 10000 + i * 10, y=part * 10000 + i * 10 + 1,
                            z=part * 10000 + i * 10 + 2, visibility=part * 10000 + i * 10 + 3)
            for i in range(n)])
    return SimpleNamespace(pose_landmarks=points(1, 33), face_landmarks=points(2, 468),
                           left_hand_landmarks=points(3, 21), right_hand_landmarks=points(4, 21))


def kept_points(name):
    """{(part, point)} kept by a feature set, decoded from a fake frame."""
    frame = extract_keypoints(fake_results())
    return {(int(v) // 10000, int(v) % 10000 // 10) for v in frame[feature_indices(name)]}


@pytest.mark.parametrize(('name', 'size'), [
    ('all', 1662), ('hands_pose', 218), ('hands_pose_lips', 338), ('hands_pose_face', 566)])
def test_feature_set_sizes(name, size):
    columns = feature_indices(name)
    assert len(columns) == size
    assert columns == sorted(set(columns))
    assert 0 <= columns[0] and columns[-1] < N_KEYPOINT_VALUES


def test_layout_matches_extract_keypoints():
    frame = extract_keypoints(fake_results())
    assert len(frame) == N_KEYPOINT_VALUES
    assert frame[FACE_START] == 20000  # face point 0, x
    assert frame[LEFT_HAND_START] == 30000  # left hand point 0, x
    assert frame[-1] == 40000 + 20 * 10 + 2  # right hand point 20, z


@pytest.mark.parametrize('name', [n for n in FEATURE_SETS if n != 'all'])
def test_every_subset_keeps_both_hands_and_upper_body_only(name):
    kept = kept_points(name)
    assert {(3, i) for i in range(21)} <= kept  # left hand
    assert {(4, i) for i in range(21)} <= kept  # right hand
    pose = {i for part, i in kept if part == 1}
    assert pose == set(range(23))  # head, shoulders, arms; no hips or legs


def test_face_regions():
    lips = {i for part, i in kept_points('hands_pose_lips') if part == 2}
    face = {i for part, i in kept_points('hands_pose_face') if part == 2}
    assert not {i for part, i in kept_points('hands_pose') if part == 2}
    assert len(lips) == 40 and {0, 13, 14, 17} <= lips  # lip centers
    assert lips < face and {33, 263, 1} <= face  # eye corners, nose tip
    assert 10 not in face and 152 not in face  # forehead top, chin bottom


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError, match='unknown feature set'):
        feature_indices('hands_only')


def test_model_uses_only_selected_columns():
    torch.manual_seed(0)
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 5, feature_index=columns, **SMALL).to(DEVICE).eval()
    assert model.lstm1.input_size == len(columns)

    rng = np.random.default_rng(0)
    frames = rng.standard_normal((12, N_KEYPOINT_VALUES)).astype('float32')
    dropped = sorted(set(range(N_KEYPOINT_VALUES)) - set(columns))
    changed_dropped, changed_kept = frames.copy(), frames.copy()
    changed_dropped[:, dropped] += 5.0
    changed_kept[:, columns[0]] += 5.0

    def run(f):
        x, lengths = make_batch([f])
        with torch.no_grad():
            return model(x.to(DEVICE), lengths)

    assert torch.allclose(run(frames), run(changed_dropped))
    assert not torch.allclose(run(frames), run(changed_kept))


def save_checkpoint(path, model, extra):
    torch.save({'model_state': model.state_dict(), 'actions': ['A', 'B', 'C'],
                'n_features': N_KEYPOINT_VALUES, 'lstm_sizes': list(model.lstm_sizes),
                'dense_sizes': list(model.dense_sizes), **extra}, path)


def test_checkpoint_round_trip_keeps_feature_selection(tmp_path):
    torch.manual_seed(0)
    columns = feature_indices('hands_pose_lips')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, **SMALL).to(DEVICE).eval()
    save_checkpoint(tmp_path / 'm.pt', model, {'features': 'hands_pose_lips', 'feature_index': columns})

    loaded, _ = load_trained_model(tmp_path / 'm.pt')
    assert loaded.feature_index.tolist() == columns
    x, lengths = make_batch([np.random.default_rng(1).standard_normal((9, N_KEYPOINT_VALUES)).astype('float32')])
    with torch.no_grad():
        assert torch.allclose(model(x.to(DEVICE), lengths), loaded(x.to(DEVICE), lengths))


def test_checkpoint_without_feature_index_uses_every_column(tmp_path):
    """Models saved before feature sets existed still load and use all 1662 values."""
    model = SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL)
    save_checkpoint(tmp_path / 'old.pt', model, {})
    loaded, _ = load_trained_model(tmp_path / 'old.pt')
    assert loaded.feature_index is None
    assert loaded.lstm1.input_size == N_KEYPOINT_VALUES
    assert not loaded.bidirectional


def test_checkpoint_round_trip_keeps_bidirectional(tmp_path):
    torch.manual_seed(0)
    model = SignLSTM(N_KEYPOINT_VALUES, 3, bidirectional=True, **SMALL).to(DEVICE).eval()
    save_checkpoint(tmp_path / 'bi.pt', model, {'bidirectional': True})

    loaded, _ = load_trained_model(tmp_path / 'bi.pt')
    assert loaded.bidirectional
    x, lengths = make_batch([np.random.default_rng(2).standard_normal((9, N_KEYPOINT_VALUES)).astype('float32')])
    with torch.no_grad():
        assert torch.allclose(model(x.to(DEVICE), lengths), loaded(x.to(DEVICE), lengths))


def test_live_detection_sees_the_camera_frame_unflipped():
    """MediaPipe (and so the model) must get the frame as filmed, like the
    training videos; only the image shown on screen is mirrored."""
    from asl_data.sign_detect import detect_for_display

    seen = []

    class FakeHolistic:
        def process(self, rgb):
            seen.append(rgb.copy())
            return SimpleNamespace(pose_landmarks=None, face_landmarks=None,
                                   left_hand_landmarks=None, right_hand_landmarks=None)

    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[:, 0] = (255, 0, 0)  # blue (BGR) left column
    shown, results = detect_for_display(frame, FakeHolistic())
    assert (seen[0][:, 0] == (0, 0, 255)).all()  # same left column, in RGB: not flipped
    assert (shown[:, -1] == (255, 0, 0)).all() and not shown[:, 0].any()  # display is mirrored
    assert results.pose_landmarks is None
    assert (frame[:, 0] == (255, 0, 0)).all()  # the camera frame itself is untouched
