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


def test_bidirectional_checkpoint_is_refused_with_a_clear_message(tmp_path):
    model = SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL)
    save_checkpoint(tmp_path / 'bi.pt', model, {'bidirectional': True})
    with pytest.raises(SystemExit, match='bidirectional model, which is no longer supported'):
        load_trained_model(tmp_path / 'bi.pt')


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


# --- Batch A: visibility, hand gaps, rest frames, hand-to-face ---

def batch(frames_list):
    x, lengths = make_batch(frames_list)
    return x, lengths


def right_hand(frames):
    return frames[:, RIGHT_HAND_START:RIGHT_HAND_START + 63]


def signing_record(rest_before=0, rest_after=0, n_sign=10, seed=0):
    """body_record frames with the right hand detected only while signing:
    rest_before and rest_after frames have no hands (hands down)."""
    frames = body_record(rest_before + n_sign + rest_after, seed)
    frames[:, RIGHT_HAND_START:] = 0
    frames[:rest_before, :FACE_START] = frames[rest_before:rest_before + 1, :FACE_START]  # still body
    rng = np.random.default_rng(seed + 1)
    right_hand(frames)[rest_before:rest_before + n_sign] = rng.uniform(0.3, 0.7, (n_sign, 63))
    return frames


def test_fill_hand_gaps_draws_a_straight_line_across_a_short_gap():
    from asl_data.sign_detect import fill_hand_gaps
    frames = signing_record()
    right_hand(frames)[3:5] = 0  # lost for 2 frames
    out = fill_hand_gaps(torch.as_tensor(frames)[None])[0].numpy()
    before, after = right_hand(frames)[2], right_hand(frames)[5]
    assert np.allclose(right_hand(out)[3], before + (after - before) / 3, atol=1e-6)
    assert np.allclose(right_hand(out)[4], before + 2 * (after - before) / 3, atol=1e-6)
    keep = [i for i in range(10) if i not in (3, 4)]
    assert np.array_equal(out[keep], frames[keep])


def test_fill_hand_gaps_leaves_long_gaps_and_the_ends_alone():
    from asl_data.sign_detect import MAX_HAND_GAP, fill_hand_gaps
    frames = signing_record(rest_before=3, n_sign=MAX_HAND_GAP + 6, rest_after=3)
    right_hand(frames)[5:5 + MAX_HAND_GAP + 1] = 0  # one frame too long
    x, _ = batch([frames, signing_record(n_sign=4)])  # the second is padded with zeros
    out = fill_hand_gaps(x).numpy()
    assert np.array_equal(out[0], frames)  # long gap, start and end not filled
    assert not right_hand(out[1])[4:].any()  # padding never filled


def test_visibility_mask_drops_pose_guesses_but_keeps_a_wrist_whose_hand_was_found():
    from asl_data.sign_detect import mask_hidden_pose
    frames = signing_record(rest_after=2)
    frames[:, 13 * 4 + 3] = 0.2  # left elbow hidden
    frames[:, 16 * 4 + 3] = 0.2  # right wrist low visibility in every frame
    frames[:, 14 * 4 + 3] = 0.9  # right elbow clearly visible
    out = mask_hidden_pose(torch.as_tensor(frames)[None])[0].numpy()
    assert not out[:, 13 * 4:13 * 4 + 3].any()
    assert np.array_equal(out[:, 13 * 4 + 3], frames[:, 13 * 4 + 3])  # visibility itself kept
    assert np.array_equal(out[:, 14 * 4:14 * 4 + 4], frames[:, 14 * 4:14 * 4 + 4])
    # Right hand found in frames 0-9: its wrist is kept there, dropped in the 2 rest frames
    assert np.array_equal(out[:10, 16 * 4:16 * 4 + 3], frames[:10, 16 * 4:16 * 4 + 3])
    assert not out[10:, 16 * 4:16 * 4 + 3].any()


def test_trim_rest_keeps_the_signing_frames_and_a_small_margin():
    from asl_data.sign_detect import REST_MARGIN, cut_rest_frames
    frames = signing_record(rest_before=8, n_sign=10, rest_after=6)
    no_hands = body_record(12, seed=3)
    no_hands[:, RIGHT_HAND_START:] = 0
    x, lengths = batch([frames, no_hands])
    out, new_lengths = cut_rest_frames(x, lengths)
    assert new_lengths.tolist() == [10 + 2 * REST_MARGIN, 12]  # no hands at all: kept whole
    assert np.array_equal(out[0, :new_lengths[0]].numpy(), frames[8 - REST_MARGIN:18 + REST_MARGIN])
    assert not out[0, new_lengths[0]:].any()
    assert np.array_equal(out[1, :12].numpy(), no_hands)


def test_hand_face_distances_measure_hand_points_from_nose_and_mouth():
    from asl_data.sign_detect import HAND_FACE_POINTS, hand_face_offsets
    frames = signing_record()
    frames[:, 0:3] = (0.5, 0.3, 0)  # nose
    frames[:, 9 * 4:9 * 4 + 3] = (0.48, 0.36, 0)  # mouth corners: center (0.5, 0.36)
    frames[:, 10 * 4:10 * 4 + 3] = (0.52, 0.36, 0)
    out = hand_face_offsets(torch.as_tensor(frames)[None])[0].numpy()
    assert out.shape == (10, 2 * len(HAND_FACE_POINTS) * 2 * 2)
    hand = right_hand(frames).reshape(10, 21, 3)
    right = out[:, out.shape[1] // 2:].reshape(10, len(HAND_FACE_POINTS), 2, 2)
    for i, point in enumerate(HAND_FACE_POINTS):
        assert np.allclose(right[:, i, 0], hand[:, point, :2] - (0.5, 0.3), atol=1e-6)
        assert np.allclose(right[:, i, 1], hand[:, point, :2] - (0.5, 0.36), atol=1e-6)
    assert not out[:, :out.shape[1] // 2].any()  # left hand not found


def test_trimmed_model_ignores_how_long_the_signer_rests():
    torch.manual_seed(0)
    model = SignLSTM(N_KEYPOINT_VALUES, 3, trim_rest=True, **SMALL).to(DEVICE).eval()

    def run(f):
        x, lengths = make_batch([f])
        with torch.no_grad():
            return model(x.to(DEVICE), lengths)

    long = signing_record(rest_before=15, rest_after=12)
    short = long[11:-9]  # the same signing frames with 4 rest frames before and 3 after
    assert torch.allclose(run(short), run(long), atol=1e-5)


def test_model_with_all_of_batch_a_adds_the_hand_face_inputs_and_runs():
    from asl_data.sign_detect import HAND_FACE_VALUES, HAND_SHAPE_VALUES
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, body_norm=True, hand_norm=True,
                     velocity=True, fill_hands=True, trim_rest=True, hand_face=True, visibility_mask=True,
                     **SMALL).to(DEVICE).eval()
    assert model.lstm1.input_size == 2 * (len(columns) + HAND_SHAPE_VALUES + HAND_FACE_VALUES)
    x, lengths = make_batch([signing_record(rest_before=5, rest_after=5), signing_record(seed=4)])
    with torch.no_grad():
        out = model(x.to(DEVICE), lengths)
    assert out.shape == (2, 3) and torch.isfinite(out).all()


def test_checkpoint_round_trip_keeps_batch_a(tmp_path):
    flags = {'fill_hands': True, 'trim_rest': True, 'hand_face': True, 'visibility_mask': True}
    torch.manual_seed(0)
    model = SignLSTM(N_KEYPOINT_VALUES, 3, **flags, **SMALL).to(DEVICE).eval()
    save_checkpoint(tmp_path / 'a.pt', model, flags)
    loaded, _ = load_trained_model(tmp_path / 'a.pt')
    assert all(getattr(loaded, name) for name in flags)
    x, lengths = make_batch([signing_record(rest_before=5, rest_after=5)])
    with torch.no_grad():
        assert torch.allclose(model(x.to(DEVICE), lengths), loaded(x.to(DEVICE), lengths))
    save_checkpoint(tmp_path / 'old.pt', SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL), {})
    old, _ = load_trained_model(tmp_path / 'old.pt')
    assert not any(getattr(old, name) for name in flags)


def test_found_flags_say_which_hands_were_found_in_each_frame():
    x, lengths = make_batch([signing_record(rest_after=2)])
    out, _ = __import__('asl_data.sign_detect', fromlist=['prepare_frames']).prepare_frames(
        x, lengths, found_flags=True)
    assert out.shape[-1] == N_KEYPOINT_VALUES + 2
    assert out[0, :10, -2:].tolist() == [[0.0, 1.0]] * 10  # only the right hand, while signing
    assert out[0, 10:, -2:].tolist() == [[0.0, 0.0]] * 2


def test_found_flags_come_last_without_a_velocity_of_their_own():
    from asl_data.sign_detect import HAND_SHAPE_VALUES, prepare_frames
    x, lengths = make_batch([signing_record(rest_after=2)])
    out, _ = prepare_frames(x, lengths, body_norm=True, hand_norm=True, velocity=True, found_flags=True)
    assert out.shape[-1] == 2 * (N_KEYPOINT_VALUES + HAND_SHAPE_VALUES) + 2
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, hand_norm=True, velocity=True,
                     found_flags=True, **SMALL)
    assert model.lstm1.input_size == 2 * (len(columns) + HAND_SHAPE_VALUES) + 2
    assert model.feature_index[-2:].tolist() == [out.shape[-1] - 2, out.shape[-1] - 1]


def test_found_flags_tell_a_missing_hand_from_one_at_the_chest_center():
    """After body_norm a missing hand (0, 0) sits where a hand at the chest
    center would be; with found_flags the model can tell them apart."""
    missing = signing_record()
    right_hand(missing)[:] = 0
    at_center = signing_record()
    right_hand(at_center)[:] = np.tile([0.5, 0.5, 0.0], 21)  # every point at the shoulder center

    from asl_data.sign_detect import prepare_frames
    x, lengths = make_batch([missing, at_center])
    without, _ = prepare_frames(x, lengths, body_norm=True)
    with_flags, _ = prepare_frames(x, lengths, body_norm=True, found_flags=True)
    assert torch.equal(without[0], without[1])  # the model would get the same numbers
    assert with_flags[0, :, -1].tolist() == [0.0] * 10 and with_flags[1, :, -1].tolist() == [1.0] * 10


def test_checkpoint_round_trip_keeps_found_flags(tmp_path):
    model = SignLSTM(N_KEYPOINT_VALUES, 3, found_flags=True, **SMALL)
    save_checkpoint(tmp_path / 'f.pt', model, {'found_flags': True})
    assert load_trained_model(tmp_path / 'f.pt')[0].found_flags
    save_checkpoint(tmp_path / 'old.pt', SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL), {})
    assert not load_trained_model(tmp_path / 'old.pt')[0].found_flags


# --- Batch B: dominant hand, smoothing, level shoulders, finger angles ---

def moving_hand_record(side, n_frames=10, seed=0):
    """body_record frames where one hand ('left' or 'right') moves across the
    image and the other stays still."""
    frames = body_record(n_frames, seed)
    rng = np.random.default_rng(seed + 5)
    still = rng.uniform(0.3, 0.7, 63)
    moving = rng.uniform(0.3, 0.5, 63)
    for start, name in ((LEFT_HAND_START, 'left'), (RIGHT_HAND_START, 'right')):
        frames[:, start:start + 63] = still
        if name == side:
            frames[:, start:start + 63] = moving + np.linspace(0, 0.2, n_frames)[:, None]
    return frames


def test_dominant_hand_mirrors_videos_signed_mainly_with_the_left_hand():
    from asl_data.augment import mirror_frames
    from asl_data.sign_detect import to_dominant_right
    left, right = moving_hand_record('left'), moving_hand_record('right', seed=1)
    x, _ = make_batch([left, right])
    out = to_dominant_right(x).numpy()
    assert np.allclose(out[0], mirror_frames(left), atol=1e-6)
    assert np.array_equal(out[1], right)


def test_smooth_frames_averages_each_value_with_its_found_neighbours():
    from asl_data.sign_detect import smooth_frames
    frames = signing_record(rest_after=2)
    out = smooth_frames(torch.as_tensor(frames)[None])[0].numpy()
    hand = right_hand(frames)
    assert np.allclose(right_hand(out)[4], 0.25 * hand[3] + 0.5 * hand[4] + 0.25 * hand[5], atol=1e-6)
    assert np.allclose(right_hand(out)[9], (0.25 * hand[8] + 0.5 * hand[9]) / 0.75, atol=1e-6)  # next is missing
    assert not right_hand(out)[10:].any()  # missing stays missing
    still = np.tile(frames[:1], (6, 1))
    assert np.allclose(smooth_frames(torch.as_tensor(still)[None])[0].numpy(), still, atol=1e-6)


def test_level_shoulders_undoes_a_tilt_of_the_body():
    from asl_data.augment import transform_frames
    from asl_data.sign_detect import normalize_to_body
    frames = body_record()
    tilted = transform_frames(frames, angle_deg=12)

    def level(f):
        return normalize_to_body(torch.as_tensor(f)[None], level=True)[0].numpy()

    assert np.allclose(level(tilted), level(frames), atol=1e-4)
    assert np.allclose(level(frames), normalized(frames), atol=1e-5)  # already level: unchanged
    assert not np.allclose(normalized(tilted), normalized(frames), atol=1e-2)


def finger_hand(bend_index=False):
    """One right hand with every finger straight up from the wrist (index
    finger bent 90 degrees at its middle joint if bend_index)."""
    frames = body_record(1)
    frames[:, LEFT_HAND_START:] = 0
    hand = np.zeros((21, 3), dtype='float32')
    for finger, x in enumerate((0.40, 0.45, 0.50, 0.55, 0.60)):
        for joint in range(4):
            hand[1 + 4 * finger + joint] = (x, 0.5 - 0.03 * (joint + 1), 0)
    hand[0] = (0.5, 0.5, 0)
    if bend_index:
        hand[7] = hand[6] + (0.03, 0, 0)
        hand[8] = hand[6] + (0.06, 0, 0)
    right_hand(frames)[:] = hand.reshape(-1)
    return frames


def test_finger_angles_measure_how_much_each_joint_bends():
    from asl_data.sign_detect import FINGER_ANGLE_VALUES, finger_joint_angles
    straight = finger_joint_angles(torch.as_tensor(finger_hand()))[0].numpy()
    bent = finger_joint_angles(torch.as_tensor(finger_hand(bend_index=True)))[0].numpy()
    assert straight.shape == (FINGER_ANGLE_VALUES,)
    right = straight[FINGER_ANGLE_VALUES // 2:]
    assert not straight[:FINGER_ANGLE_VALUES // 2].any()  # left hand not found
    # Index finger bends: the joint at point 6 (between bones 5-6 and 6-7) is now 90 degrees
    changed = np.flatnonzero(~np.isclose(bent[FINGER_ANGLE_VALUES // 2:], right, atol=1e-5))
    assert np.isclose(bent[FINGER_ANGLE_VALUES // 2:][4], 0.0, atol=1e-5)  # cos 90 degrees
    # Only that joint and the spread between the index finger and its neighbours
    assert changed.tolist() == [4, 15, 16]


def test_finger_angles_ignore_where_the_hand_is_its_size_and_its_turn():
    from asl_data.augment import transform_frames
    from asl_data.sign_detect import finger_joint_angles
    frames = finger_hand(bend_index=True)
    moved = transform_frames(frames, angle_deg=25, scale=1.3, shift=(0.05, -0.02))
    assert np.allclose(finger_joint_angles(torch.as_tensor(moved)).numpy(),
                       finger_joint_angles(torch.as_tensor(frames)).numpy(), atol=1e-4)


def test_model_with_batch_b_adds_finger_angle_inputs_and_runs():
    from asl_data.sign_detect import FINGER_ANGLE_VALUES, HAND_SHAPE_VALUES
    columns = feature_indices('hands_pose')
    model = SignLSTM(N_KEYPOINT_VALUES, 3, feature_index=columns, body_norm=True, hand_norm=True, velocity=True,
                     dominant_hand=True, smooth=True, level_shoulders=True, finger_angles=True,
                     **SMALL).to(DEVICE).eval()
    assert model.lstm1.input_size == 2 * (len(columns) + HAND_SHAPE_VALUES + FINGER_ANGLE_VALUES)
    x, lengths = make_batch([moving_hand_record('left'), signing_record(seed=4)])
    with torch.no_grad():
        out = model(x.to(DEVICE), lengths)
    assert out.shape == (2, 3) and torch.isfinite(out).all()


def test_checkpoint_round_trip_keeps_batch_b(tmp_path):
    flags = {'dominant_hand': True, 'smooth': True, 'level_shoulders': True, 'finger_angles': True}
    torch.manual_seed(0)
    model = SignLSTM(N_KEYPOINT_VALUES, 3, body_norm=True, **flags, **SMALL).to(DEVICE).eval()
    save_checkpoint(tmp_path / 'b.pt', model, {'body_norm': True, **flags})
    loaded, _ = load_trained_model(tmp_path / 'b.pt')
    assert all(getattr(loaded, name) for name in flags)
    x, lengths = make_batch([moving_hand_record('left')])
    with torch.no_grad():
        assert torch.allclose(model(x.to(DEVICE), lengths), loaded(x.to(DEVICE), lengths))
    save_checkpoint(tmp_path / 'old.pt', SignLSTM(N_KEYPOINT_VALUES, 3, **SMALL), {})
    old, _ = load_trained_model(tmp_path / 'old.pt')
    assert not any(getattr(old, name) for name in flags)


def test_left_hand_leads_tells_which_hand_moves_more():
    from asl_data.sign_detect import left_hand_leads
    x = torch.from_numpy(np.stack([moving_hand_record('left'), moving_hand_record('right')]))
    assert left_hand_leads(x).tolist() == [True, False]
