"""Tests for what train_split.py adds to train.py (the rest is tested in test_train.py)."""

from pathlib import Path

import numpy as np
import pytest

from asl_data.train_split import load_split_files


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
    write_csv(splits / 'train.csv', header, [['P1', '11-APPLE.mp4', 'APPLE', 'x'], ['P1', '44-NOT MIND.mp4', 'NOTMIND', 'x']])
    write_csv(splits / 'val.csv', header, [['P2', '22-APPLE.mp4', 'APPLE', 'x']])
    write_csv(splits / 'test.csv', header, [['P3', '55-NOT MIND.mp4', 'NOTMIND', 'x'], ['P3', '33-APPLE 2.mp4', 'APPLE', 'x']])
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
