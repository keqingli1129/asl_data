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
    RIGHT_HAND_START,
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


def body_record(n_frames=10, seed=0):
    """Random keypoints (0.2-0.8) with the shoulders (pose 11 and 12) at
    (0.4, 0.5) and (0.6, 0.5): center (0.5, 0.5), width 0.2. Left hand undetected."""
    rng = np.random.default_rng(seed)
    frames = rng.uniform(0.2, 0.8, size=(n_frames, N_KEYPOINT_VALUES)).astype('float32')
    frames[:, 11 * 4:11 * 4 + 3] = (0.4, 0.5, 0.1)
    frames[:, 12 * 4:12 * 4 + 3] = (0.6, 0.5, 0.1)
    frames[:, LEFT_HAND_START:LEFT_HAND_START + 63] = 0
    return frames


def normalized(frames):
    from asl_data.sign_detect import normalize_to_body
    return normalize_to_body(torch.as_tensor(frames)[None])[0].numpy()


def test_body_normalization_centers_on_the_shoulders_and_scales_by_their_width():
    frames = body_record()
    out = normalized(frames)
    assert np.allclose(out[:, 11 * 4:11 * 4 + 3], (-0.5, 0.0, 0.5))  # (0.4-0.5)/0.2, 0, 0.1/0.2
    assert np.allclose(out[:, 12 * 4:12 * 4 + 3], (0.5, 0.0, 0.5))
    nose = frames[:, FACE_START + 3:FACE_START + 6]  # face point 1, nose tip
    assert np.allclose(out[:, FACE_START + 3:FACE_START + 6],
                       np.column_stack([(nose[:, 0] - 0.5) / 0.2, (nose[:, 1] - 0.5) / 0.2, nose[:, 2] / 0.2]),
                       atol=1e-5)
    assert not out[:, LEFT_HAND_START:LEFT_HAND_START + 63].any()  # undetected stays zero
    visibility = frames[:, :FACE_START].reshape(-1, 33, 4)[..., 3]
    assert np.array_equal(out[:, :FACE_START].reshape(-1, 33, 4)[..., 3], visibility)  # untouched


def test_body_normalization_removes_where_the_signer_stands_and_their_size():
    from asl_data.augment import transform_frames
    frames = body_record()
    moved = transform_frames(frames, scale=1.3, shift=(0.07, -0.04))  # bigger and off to one side
    assert np.allclose(normalized(moved), normalized(frames), atol=1e-4)


def test_body_normalization_uses_only_frames_with_shoulders():
    """Padding and frames where MediaPipe missed the body do not move the center."""
    frames = body_record()
    with_gaps = np.concatenate([frames, np.zeros((5, N_KEYPOINT_VALUES), dtype='float32')])
    with_gaps[3] = 0
    out = normalized(with_gaps)
    keep = [i for i in range(10) if i != 3]
    assert np.allclose(out[keep], normalized(frames)[keep])
    assert not out[3].any() and not out[10:].any()


def test_body_normalization_without_shoulders_assumes_a_typical_signer():
    from asl_data.sign_detect import TYPICAL_SHOULDER_WIDTH
    frames = body_record()
    frames[:, :FACE_START] = 0  # no pose at all
    out = normalized(frames)
    nose = frames[:, FACE_START + 3]
    assert np.allclose(out[:, FACE_START + 3], (nose - 0.5) / TYPICAL_SHOULDER_WIDTH, atol=1e-5)
    assert np.isfinite(out).all()


def test_body_normalized_model_ignores_position_and_size():
    from asl_data.augment import transform_frames
    torch.manual_seed(0)
    model = SignLSTM(N_KEYPOINT_VALUES, 3, body_norm=True, **SMALL).to(DEVICE).eval()
    frames = body_record()
    moved = transform_frames(frames, scale=0.8, shift=(-0.05, 0.03))

    def run(f):
        x, lengths = make_batch([f])
        with torch.no_grad():
            return model(x.to(DEVICE), lengths)

    assert torch.allclose(run(frames), run(moved), atol=1e-4)
    plain = SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL).to(DEVICE).eval()
    plain.load_state_dict(model.state_dict())
    x, lengths = make_batch([moved])
    with torch.no_grad():
        assert not torch.allclose(plain(x.to(DEVICE), lengths), run(frames), atol=1e-4)


def test_checkpoint_round_trip_keeps_body_normalization(tmp_path):
    model = SignLSTM(N_KEYPOINT_VALUES, 3, body_norm=True, **SMALL)
    save_checkpoint(tmp_path / 'norm.pt', model, {'body_norm': True})
    assert load_trained_model(tmp_path / 'norm.pt')[0].body_norm
    save_checkpoint(tmp_path / 'old.pt', SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL), {})
    assert not load_trained_model(tmp_path / 'old.pt')[0].body_norm


def hand_record(n_frames=6, seed=0):
    """Random frames whose right hand has its wrist (0) at (0.6, 0.5, 0) and
    middle finger knuckle (9) 0.1 above it, so the hand size is 0.1. Left hand undetected."""
    frames = body_record(n_frames, seed)
    hand = frames[:, RIGHT_HAND_START:].reshape(n_frames, 21, 3)
    hand[:, 0] = (0.6, 0.5, 0.0)
    hand[:, 9] = (0.6, 0.4, 0.0)
    return frames


def shapes(frames):
    from asl_data.sign_detect import hand_shapes
    return hand_shapes(torch.as_tensor(frames)[None])[0].numpy()


def test_hand_shapes_measure_each_hand_from_its_wrist_in_hand_sizes():
    frames = hand_record()
    out = shapes(frames)
    assert out.shape == (6, 2 * 21 * 3)
    left, right = out[:, :63].reshape(6, 21, 3), out[:, 63:].reshape(6, 21, 3)
    assert not left.any()  # undetected hand stays zero
    assert np.allclose(right[:, 0], 0)  # wrist at the origin
    assert np.allclose(right[:, 9], (0, -1, 0))  # knuckle one hand size above it
    tip = frames[:, RIGHT_HAND_START + 8 * 3:RIGHT_HAND_START + 9 * 3]  # index fingertip
    assert np.allclose(right[:, 8], (tip - (0.6, 0.5, 0.0)) / 0.1, atol=1e-5)


def test_hand_shapes_ignore_where_the_hand_is_and_how_big_it_is():
    frames = hand_record()
    moved = frames.copy()
    hand = moved[:, RIGHT_HAND_START:].reshape(6, 21, 3)
    hand[:] = (hand - hand[:, :1]) * 1.7 + (0.2, 0.3, 0.05)  # bigger hand, elsewhere
    assert np.allclose(shapes(moved), shapes(frames), atol=1e-5)


def test_hand_norm_model_adds_the_hand_shapes_to_its_inputs():
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, hand_norm=True, **SMALL)
    assert model.lstm1.input_size == len(columns) + 126
    assert len(model.feature_mean) == N_KEYPOINT_VALUES + 126
    every = SignLSTM(N_KEYPOINT_VALUES, 3, hand_norm=True, **SMALL)
    assert every.lstm1.input_size == N_KEYPOINT_VALUES + 126


def test_hand_norm_model_sees_a_change_of_hand_shape_alone():
    """Moving only the shape columns' source (one finger) must change the
    prediction even when the absolute hand columns are not used."""
    torch.manual_seed(0)
    pose_only = [i for i in feature_indices('hands_pose') if i < FACE_START]
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=pose_only, hand_norm=True, **SMALL).to(DEVICE).eval()
    frames = hand_record()
    bent = frames.copy()
    bent[:, RIGHT_HAND_START + 8 * 3] += 0.05  # index fingertip moves

    def run(f):
        x, lengths = make_batch([f])
        with torch.no_grad():
            return model(x.to(DEVICE), lengths)

    assert not torch.allclose(run(frames), run(bent))


def test_checkpoint_round_trip_keeps_hand_norm(tmp_path):
    torch.manual_seed(0)
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, hand_norm=True, **SMALL).to(DEVICE).eval()
    save_checkpoint(tmp_path / 'hand.pt', model, {'feature_index': columns, 'hand_norm': True})
    loaded, _ = load_trained_model(tmp_path / 'hand.pt')
    assert loaded.hand_norm
    x, lengths = make_batch([hand_record()])
    with torch.no_grad():
        assert torch.allclose(model(x.to(DEVICE), lengths), loaded(x.to(DEVICE), lengths))
    save_checkpoint(tmp_path / 'old.pt', SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL), {})
    assert not load_trained_model(tmp_path / 'old.pt')[0].hand_norm


def test_frame_velocity_is_the_change_since_the_previous_frame():
    from asl_data.sign_detect import frame_velocity
    x = torch.tensor([[[0.1, 0.5], [0.3, 0.0], [0.6, 0.2], [0.6, 0.4]]])  # (1 video, 4 frames, 2 values)
    v = frame_velocity(x)[0]
    assert v.shape == (4, 2)
    assert torch.allclose(v[:, 0], torch.tensor([0.0, 0.2, 0.3, 0.0]))  # first frame has no motion
    # The second value was not detected in frame 1: no motion into or out of it
    assert torch.allclose(v[:, 1], torch.tensor([0.0, 0.0, 0.0, 0.2]))


def test_velocity_model_doubles_its_inputs():
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, hand_norm=True, velocity=True, **SMALL)
    assert model.lstm1.input_size == 2 * (len(columns) + 126)
    assert len(model.feature_mean) == 2 * (N_KEYPOINT_VALUES + 126)
    every = SignLSTM(N_KEYPOINT_VALUES, 3, velocity=True, **SMALL)
    assert every.lstm1.input_size == 2 * N_KEYPOINT_VALUES


def test_velocity_model_uses_the_motion_of_its_chosen_columns_only():
    """Motion of a point outside FEATURES cannot change the prediction;
    motion of a chosen one does."""
    torch.manual_seed(0)
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, velocity=True, **SMALL).to(DEVICE).eval()
    frames = body_record()
    faster = frames.copy()
    faster[1::2, RIGHT_HAND_START] += 0.05  # right wrist jitters every other frame
    unused = frames.copy()
    unused[1::2, FACE_START] += 0.05  # a face point, not in hands_pose

    def run(f):
        x, lengths = make_batch([f])
        with torch.no_grad():
            return model(x.to(DEVICE), lengths)

    assert torch.allclose(run(frames), run(unused))
    assert not torch.allclose(run(frames), run(faster))


def test_checkpoint_round_trip_keeps_velocity(tmp_path):
    torch.manual_seed(0)
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, hand_norm=True, velocity=True,
                     **SMALL).to(DEVICE).eval()
    save_checkpoint(tmp_path / 'v.pt', model, {'feature_index': columns, 'hand_norm': True, 'velocity': True})
    loaded, _ = load_trained_model(tmp_path / 'v.pt')
    assert loaded.velocity
    x, lengths = make_batch([hand_record()])
    with torch.no_grad():
        assert torch.allclose(model(x.to(DEVICE), lengths), loaded(x.to(DEVICE), lengths))
    save_checkpoint(tmp_path / 'old.pt', SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL), {})
    assert not load_trained_model(tmp_path / 'old.pt')[0].velocity
