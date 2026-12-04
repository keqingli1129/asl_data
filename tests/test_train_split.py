"""Tests for what train_split.py adds to train.py (the rest is tested in test_train.py)."""

from pathlib import Path

import numpy as np
import pytest

from asl_data.train_split import (
    feature_stats,
    final_report,
    load_split_files,
    split_glosses,
    split_signers,
)


def write_csv(path, header, rows):
    path.write_text('\n'.join([','.join(header)] + [','.join(r) for r in rows]) + '\n', encoding='utf-8')


def split_fixture(tmp_path):
    """A tiny dataset laid out like ASL Citizen after rename.py and asl-collect."""
    data = tmp_path / 'MP_Data'
    for word, n in [('APPLE', 1), ('APPLE', 2), ('NOT_MIND', 1), ('NOT_MIND', 2), ('APPLE', 3)]:
        (data / word).mkdir(parents=True, exist_ok=True)
        np.save(data / word / f'{n}.npy', np.zeros((3, 4), dtype='float32'))
    write_csv(tmp_path / 'rename_log.csv', ['old_name', 'new_name'], [
        ['11-APPLE.mp4', 'APPLE_1.mp4'], ['22-APPLE.mp4', 'APPLE_2.mp4'], ['33-APPLE 2.mp4', 'APPLE_3.mp4'],
        ['44-NOT MIND.mp4', 'NOT_MIND_1.mp4'], ['55-NOT MIND.mp4', 'NOT_MIND_2.mp4']])
    header = ['Participant ID', 'Video file', 'Gloss', 'ASL-LEX Code']
    splits = tmp_path / 'splits'
    splits.mkdir()
    write_csv(splits / 'train.csv', header, [['P1', '11-APPLE.mp4', 'APPLE', 'x'], ['P4', '44-NOT MIND.mp4', 'NOTMIND', 'x']])
    write_csv(splits / 'val.csv', header, [['P2', '22-APPLE.mp4', 'APPLE', 'x']])
    write_csv(splits / 'test.csv', header, [['P3', '55-NOT MIND.mp4', 'NOTMIND', 'x'], ['P3', '33-APPLE 2.mp4', 'APPLE2', 'x']])
    return data, splits, tmp_path / 'rename_log.csv'


def test_load_split_files_maps_each_video_to_its_record(tmp_path):
    data, splits, log = split_fixture(tmp_path)
    result = load_split_files(splits, log, data, ['APPLE', 'NOT_MIND'])
    assert set(result) == {'train', 'val', 'test'}
    names = {split: [(Path(p).parent.name, Path(p).name) for p in paths] for split, (paths, _) in result.items()}
    assert names == {'train': [('APPLE', '1.npy'), ('NOT_MIND', '1.npy')],
                     'val': [('APPLE', '2.npy')],
                     'test': [('NOT_MIND', '2.npy'), ('APPLE', '3.npy')]}
    assert {split: labels for split, (_, labels) in result.items()} == {'train': [0, 1], 'val': [0], 'test': [1, 0]}


def test_load_split_files_rejects_videos_it_cannot_find(tmp_path):
    data, splits, log = split_fixture(tmp_path)
    (data / 'APPLE' / '3.npy').unlink()
    with pytest.raises(SystemExit, match='1 videos in .*test.csv have no record'):
        load_split_files(splits, log, data, ['APPLE', 'NOT_MIND'])


def test_load_split_files_rejects_videos_missing_from_the_rename_log(tmp_path):
    data, splits, log = split_fixture(tmp_path)
    write_csv(log, ['old_name', 'new_name'], [['11-APPLE.mp4', 'APPLE_1.mp4']])
    with pytest.raises(SystemExit, match='not in the rename log'):
        load_split_files(splits, log, data, ['APPLE', 'NOT_MIND'])


def test_load_split_files_rejects_unknown_words(tmp_path):
    data, splits, log = split_fixture(tmp_path)
    with pytest.raises(SystemExit, match='not in actions'):
        load_split_files(splits, log, data, ['APPLE'])


def test_split_glosses_lists_every_gloss_of_the_three_csvs_once(tmp_path):
    _, splits, _ = split_fixture(tmp_path)
    assert split_glosses(splits) == ['APPLE', 'APPLE2', 'NOTMIND']


def test_load_split_files_with_gloss_labels_labels_records_by_the_csv_gloss(tmp_path):
    data, splits, log = split_fixture(tmp_path)
    result = load_split_files(splits, log, data, ['APPLE', 'APPLE2', 'NOTMIND'], gloss_labels=True)
    # Records are still found through the rename log; only the labels change
    assert [Path(p).parent.name for p in result['test'][0]] == ['NOT_MIND', 'APPLE']
    # APPLE_3 is the gloss APPLE2, a different sign from APPLE
    assert {split: labels for split, (_, labels) in result.items()} == {'train': [0, 2], 'val': [0], 'test': [2, 1]}


def test_load_split_files_with_gloss_labels_rejects_unknown_glosses(tmp_path):
    data, splits, log = split_fixture(tmp_path)
    with pytest.raises(SystemExit, match='glosses not in the class list'):
        load_split_files(splits, log, data, ['APPLE', 'NOTMIND'], gloss_labels=True)


def test_split_signers_counts_people_per_split(tmp_path):
    _, splits, _ = split_fixture(tmp_path)
    assert split_signers(splits) == {'train': 2, 'val': 1, 'test': 1}


def test_final_report_with_a_signer_split_says_which_number_is_for_what():
    report = final_report(0.52, 85, 10304, 'best.pt', test=(0.48, 2.9, 32941),
                          signers={'train': 35, 'val': 6, 'test': 11})
    lines = report.splitlines()
    assert lines[0] == 'Validation accuracy: 0.5200 at epoch 85 (10304 records, 6 signers)'
    assert 'Compare runs and choose settings by THIS number' in lines[1]
    assert lines[2].startswith('Test accuracy:       0.4800 (32941 records, 11 signers never used for any choice)')
    assert 'Report this number' in lines[3] and 'Do not pick runs by it' in lines[3]
    assert lines[-1] == 'Saved in best.pt'


def test_final_report_with_the_random_split_warns_it_is_optimistic():
    report = final_report(0.7882, 105, 4170, 'best.pt')
    assert report.splitlines()[0] == 'Best test accuracy: 0.7882 at epoch 105 (4170 records)'
    assert 'optimistic' in report and 'same signers as training' in report and 'SPLIT_DIR' in report
    assert report.splitlines()[-1] == 'Saved in best.pt'


def test_feature_stats_of_body_normalized_records(tmp_path):
    """With body normalization the model standardizes normalized frames, so the
    statistics must come from normalized frames too."""
    rng = np.random.default_rng(0)
    paths = []
    for i, (cx, width) in enumerate([(0.4, 0.3), (0.6, 0.5)]):  # two signers, different place and size
        frames = rng.uniform(0.2, 0.8, size=(20, 1662)).astype('float32')
        frames[:, 44:47] = (cx - width / 2, 0.5, 0.0)  # left shoulder (pose 11)
        frames[:, 48:51] = (cx + width / 2, 0.5, 0.0)  # right shoulder (pose 12)
        paths.append(str(tmp_path / f'{i}.npy'))
        np.save(paths[-1], frames)
    _, raw_std = feature_stats(paths)
    mean, std = feature_stats(paths, body_norm=True)
    assert raw_std[44] > 0.05  # left shoulder x differs between the two signers
    assert mean[44] == pytest.approx(-0.5, abs=1e-5) and std[44] < 1e-4  # same after normalizing


def test_feature_stats_with_hand_norm_cover_the_hand_shapes(tmp_path):
    path = tmp_path / '0.npy'
    np.save(path, np.random.default_rng(0).uniform(0.2, 0.8, size=(20, 1662)).astype('float32'))
    mean, std = feature_stats([str(path)], body_norm=True, hand_norm=True)
    assert len(mean) == len(std) == 1662 + 126
    assert np.allclose(mean[1662:1665], 0) and np.allclose(mean[1662 + 63:1662 + 66], 0)  # wrists at the origin


def test_feature_stats_with_velocity_cover_the_motion(tmp_path):
    frames = np.full((20, 1662), 0.5, dtype='float32')
    frames[:, 0] = 0.1 + 0.01 * np.arange(20)  # nose x moves 0.01 per frame
    path = tmp_path / '0.npy'
    np.save(path, frames)
    mean, _ = feature_stats([str(path)], velocity=True)
    assert len(mean) == 2 * 1662
    assert mean[1662] == pytest.approx(0.01 * 19 / 20, abs=1e-6)  # first frame has no motion
    assert mean[1663] == pytest.approx(0.0, abs=1e-6)  # a still value


def test_feature_stats_with_trim_rest_count_only_the_frames_the_model_reads(tmp_path):
    from asl_data.sign_detect import REST_MARGIN
    from asl_data.utils.mediapipe_utils import RIGHT_HAND_START
    frames = np.full((30, 1662), 0.5, dtype='float32')
    frames[:, RIGHT_HAND_START:] = 0
    frames[10:20, RIGHT_HAND_START:] = 0.6  # signing in frames 10-19 only
    frames[:, 0] = np.arange(30)  # nose x numbers the frames
    path = tmp_path / '0.npy'
    np.save(path, frames)
    mean, _ = feature_stats([str(path)], trim_rest=True)
    kept = np.arange(10 - REST_MARGIN, 20 + REST_MARGIN)
    assert mean[0] == pytest.approx(kept.mean())


def test_feature_stats_with_hand_face_cover_the_new_values(tmp_path):
    from asl_data.sign_detect import HAND_FACE_VALUES
    path = tmp_path / '0.npy'
    np.save(path, np.random.default_rng(0).uniform(0.2, 0.8, size=(20, 1662)).astype('float32'))
    mean, std = feature_stats([str(path)], hand_face=True)
    assert len(mean) == len(std) == 1662 + HAND_FACE_VALUES


def test_feature_stats_with_found_flags_cover_the_flags(tmp_path):
    from asl_data.utils.mediapipe_utils import RIGHT_HAND_START
    frames = np.full((20, 1662), 0.5, dtype='float32')
    frames[:5, RIGHT_HAND_START:] = 0  # right hand found in 15 of 20 frames
    path = tmp_path / '0.npy'
    np.save(path, frames)
    mean, _ = feature_stats([str(path)], found_flags=True)
    assert len(mean) == 1662 + 2
    assert mean[-2:] == pytest.approx([1.0, 0.75])


def test_feature_stats_with_finger_angles_cover_the_angles(tmp_path):
    from asl_data.sign_detect import FINGER_ANGLE_VALUES
    path = tmp_path / '0.npy'
    np.save(path, np.random.default_rng(0).uniform(0.2, 0.8, size=(20, 1662)).astype('float32'))
    mean, _ = feature_stats([str(path)], finger_angles=True)
    assert len(mean) == 1662 + FINGER_ANGLE_VALUES
    assert np.all(np.abs(mean[1662:]) <= 1)  # cosines


def test_keypoint_dataset_passes_blank_prob_to_augment(tmp_path, monkeypatch):
    import asl_data.train_split as ts
    path = tmp_path / '0.npy'
    np.save(path, np.zeros((5, 1662), dtype='float32'))
    seen = {}
    monkeypatch.setattr(ts, 'augment_record', lambda frames, rng, **kw: seen.update(kw) or frames)
    ts.KeypointDataset([str(path)], [0], augment=True, blank=True, blank_prob=0.5)[0]
    assert seen['blank'] is True and seen['blank_prob'] == 0.5


def test_split_signer_ids_lists_each_records_signer_in_csv_order(tmp_path):
    from asl_data.train_split import split_signer_ids
    _, splits, _ = split_fixture(tmp_path)
    assert split_signer_ids(splits) == {'train': ['P1', 'P4'], 'val': ['P2'], 'test': ['P3', 'P3']}


def hand_moving_record(side, n_frames=10):
    """Frames where one hand ('left' or 'right') moves across the image and the other stays still."""
    from asl_data.utils.mediapipe_utils import LEFT_HAND_START, RIGHT_HAND_START
    frames = np.full((n_frames, 1662), 0.5, dtype='float32')
    start = LEFT_HAND_START if side == 'left' else RIGHT_HAND_START
    frames[:, start:start + 63] += np.linspace(0, 0.2, n_frames, dtype='float32')[:, None]
    return frames


def test_left_handed_signers_go_by_the_majority_of_each_signers_videos(tmp_path):
    from asl_data.train_split import left_handed_signers
    sides = ['left', 'left', 'right', 'right', 'left', 'left']
    signers = ['A', 'A', 'A', 'B', 'B', 'C']
    paths = []
    for i, side in enumerate(sides):
        paths.append(str(tmp_path / f'{i}.npy'))
        np.save(paths[-1], hand_moving_record(side))
    # A: 2 of 3 left -> left-handed; B: 1 of 2 is no majority -> right; C: 1 of 1 -> left
    assert left_handed_signers(paths, signers) == {'A', 'C'}


def test_keypoint_dataset_mirrors_the_records_it_is_told_to(tmp_path):
    from asl_data.augment import mirror_frames
    from asl_data.train_split import KeypointDataset
    frames = np.random.default_rng(0).uniform(0.2, 0.8, size=(5, 1662)).astype('float32')
    paths = [str(tmp_path / f'{i}.npy') for i in range(2)]
    for p in paths:
        np.save(p, frames)
    data = KeypointDataset(paths, [0, 1], mirrored=[True, False])
    assert np.allclose(data[0][0], mirror_frames(frames)) and np.array_equal(data[1][0], frames)


def test_feature_stats_mirror_the_records_they_are_told_to(tmp_path):
    from asl_data.augment import mirror_frames
    frames = np.random.default_rng(0).uniform(0.2, 0.8, size=(20, 1662)).astype('float32')
    path = str(tmp_path / '0.npy')
    np.save(path, frames)
    mean, _ = feature_stats([path], mirrored=[True])
    assert np.allclose(mean, mirror_frames(frames).astype(np.float64).mean(0), atol=1e-6)
