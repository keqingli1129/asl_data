import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from asl_data.sign_detect import DEVICE, SignLSTM
from asl_data.train import (
    EarlyStopping,
    LengthBucketSampler,
    collate,
    evaluate,
    final_report,
    fraction_from_env,
    load_split_files,
    make_optimizer,
    record_lengths,
    sizes_from_env,
    split_signers,
    train_epoch,
)


def random_lengths(n, seed=0):
    rng = random.Random(seed)
    return [rng.randint(19, 457) for _ in range(n)]


def test_every_record_appears_exactly_once_per_epoch():
    lengths = random_lengths(1000)
    sampler = LengthBucketSampler(lengths, batch_size=64, pool_batches=4)
    for _ in range(3):
        batches = list(sampler)
        assert sorted(i for b in batches for i in b) == list(range(1000))


def test_len_matches_batches_and_only_last_batch_is_short():
    lengths = random_lengths(1000)
    for shuffle in (True, False):
        sampler = LengthBucketSampler(lengths, batch_size=64, shuffle=shuffle, pool_batches=4)
        sizes = sorted((len(b) for b in sampler), reverse=True)
        assert len(sizes) == len(sampler) == 16  # ceil(1000 / 64)
        assert sizes[:-1] == [64] * 15 and sizes[-1] == 1000 - 15 * 64


def test_batches_hold_similar_lengths():
    """Bucketed batches carry far less padding than randomly drawn ones."""
    lengths = random_lengths(5000)

    def padding_share(batches):
        padded = sum(max(lengths[i] for i in b) * len(b) for b in batches)
        return 1 - sum(lengths) / padded

    bucketed = list(LengthBucketSampler(lengths, batch_size=64))
    order = list(range(5000))
    random.Random(1).shuffle(order)
    unbucketed = [order[i:i + 64] for i in range(0, 5000, 64)]
    assert padding_share(bucketed) < 0.05
    assert padding_share(unbucketed) > 0.3


def test_shuffled_batches_change_between_epochs():
    sampler = LengthBucketSampler(random_lengths(1000), batch_size=64, pool_batches=4)
    assert list(sampler) != list(sampler)


def test_unshuffled_batches_are_fixed_and_sorted_by_length():
    lengths = random_lengths(300)
    sampler = LengthBucketSampler(lengths, batch_size=32, shuffle=False)
    first = list(sampler)
    assert first == list(sampler)
    flat = [lengths[i] for b in first for i in b]
    assert flat == sorted(lengths)


def test_record_lengths_reads_frame_counts(tmp_path):
    paths = []
    for n in (19, 75, 457):
        p = tmp_path / f'{n}.npy'
        np.save(p, np.zeros((n, 1662), dtype='float32'))
        paths.append(str(p))
    assert record_lengths(paths) == [19, 75, 457]


def test_train_epoch_and_evaluate_return_loss_and_accuracy():
    """One epoch on a tiny dataset runs end to end and reports sane values."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    items = [(rng.standard_normal((n, 8)).astype('float32'), n % 3) for n in range(5, 45)]
    batches = [collate(items[i:i + 8]) for i in range(0, len(items), 8)]
    model = SignLSTM(8, 3, lstm_sizes=(16, 16, 16), dense_sizes=(16,)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    use_amp = DEVICE.type == 'cuda'
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=use_amp)

    loss, accuracy = train_epoch(model, batches, optimizer, nn.CrossEntropyLoss(), scaler, use_amp)
    assert np.isfinite(loss) and loss > 0
    assert 0.0 <= accuracy <= 1.0
    test_loss, test_accuracy = evaluate(model, batches, use_amp)
    assert np.isfinite(test_loss) and test_loss > 0
    assert 0.0 <= test_accuracy <= 1.0


def test_evaluate_matches_a_direct_computation():
    """evaluate's loss and accuracy equal cross-entropy / argmax over all records."""
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    items = [(rng.standard_normal((n, 8)).astype('float32'), n % 3) for n in range(5, 30)]
    batches = [collate(items[i:i + 7]) for i in range(0, len(items), 7)]  # last batch is short
    model = SignLSTM(8, 3, lstm_sizes=(16, 16, 16), dense_sizes=(16,)).to(DEVICE).eval()

    with torch.no_grad():
        logits = torch.cat([model(x.to(DEVICE), lengths) for x, lengths, _ in batches])
    y = torch.tensor([label for _, label in items], device=DEVICE)
    expected_loss = nn.functional.cross_entropy(logits, y).item()
    expected_accuracy = (logits.argmax(dim=1) == y).float().mean().item()

    loss, accuracy = evaluate(model, batches, use_amp=False)
    assert loss == pytest.approx(expected_loss, rel=1e-5)
    assert accuracy == pytest.approx(expected_accuracy)


def test_early_stopping_tracks_best_and_stops_after_patience():
    stopper = EarlyStopping(patience=3)
    history = [0.10, 0.20, 0.15, 0.20, 0.25, 0.24, 0.24, 0.23]
    improved = [stopper.update(acc, epoch) for epoch, acc in enumerate(history, start=1)]
    # 0.20 at epoch 4 only ties the best, so it is not an improvement
    assert improved == [True, True, False, False, True, False, False, False]
    assert (stopper.best, stopper.best_epoch) == (0.25, 5)
    assert stopper.should_stop  # epochs 6-8: three without improvement


def test_early_stopping_counter_resets_on_improvement():
    stopper = EarlyStopping(patience=2)
    for epoch, acc in enumerate([0.5, 0.4, 0.6, 0.5], start=1):
        stopper.update(acc, epoch)
    assert not stopper.should_stop  # only one bad epoch since the 0.6 at epoch 3


@pytest.mark.parametrize(('value', 'expected'), [(None, 0.1), ('0', 0.0), ('0.25', 0.25)])
def test_fraction_from_env(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv('LABEL_SMOOTHING', raising=False)
    else:
        monkeypatch.setenv('LABEL_SMOOTHING', value)
    assert fraction_from_env('LABEL_SMOOTHING', 0.1) == expected


@pytest.mark.parametrize('value', ['1', '-0.1', 'abc'])
def test_fraction_from_env_rejects_bad_values(monkeypatch, value):
    monkeypatch.setenv('LABEL_SMOOTHING', value)
    with pytest.raises(SystemExit, match='LABEL_SMOOTHING'):
        fraction_from_env('LABEL_SMOOTHING', 0.1)


def test_optimizer_decays_weights_but_not_biases():
    model = SignLSTM(10, 4, lstm_sizes=(8, 8, 8), dense_sizes=(8,))
    optimizer = make_optimizer(model, learning_rate=0.001, weight_decay=0.05)
    assert isinstance(optimizer, torch.optim.AdamW)
    decay = {id(p): group['weight_decay'] for group in optimizer.param_groups for p in group['params']}
    params = dict(model.named_parameters())
    assert len(decay) == len(params)  # every parameter is trained, once
    for name, p in params.items():
        assert decay[id(p)] == (0.05 if p.ndim >= 2 else 0.0), name
    assert all(group['lr'] == 0.001 for group in optimizer.param_groups)


def lstm_outputs(model, n=2):
    """n forward passes over the same batch."""
    torch.manual_seed(1)
    x, lengths = torch.randn(3, 6, 10, device=DEVICE), torch.tensor([6, 4, 2])
    return [model(x, lengths) for _ in range(n)]


def test_lstm_dropout_is_random_in_training_only():
    # No Dense layers, so the head has no dropout of its own
    torch.manual_seed(0)
    model = SignLSTM(10, 4, lstm_sizes=(8, 8, 8), dense_sizes=(), lstm_dropout=0.5).to(DEVICE)
    first, second = lstm_outputs(model.train())
    assert not torch.allclose(first, second)  # a new dropout mask each pass
    first, second = lstm_outputs(model.eval())
    assert torch.equal(first, second)


def test_no_lstm_dropout_by_default():
    model = SignLSTM(10, 4, lstm_sizes=(8, 8, 8), dense_sizes=()).to(DEVICE).train()
    assert model.lstm_dropout == 0
    first, second = lstm_outputs(model)
    assert torch.equal(first, second)


def test_lstm_dropout_adds_no_weights():
    """Same saved weights with or without it, so older checkpoints still load."""
    torch.manual_seed(0)
    plain = SignLSTM(10, 4, lstm_sizes=(8, 8, 8), dense_sizes=(8,)).to(DEVICE).eval()
    dropped = SignLSTM(10, 4, lstm_sizes=(8, 8, 8), dense_sizes=(8,), lstm_dropout=0.3).to(DEVICE)
    dropped.load_state_dict(plain.state_dict())
    with torch.no_grad():
        assert torch.equal(lstm_outputs(plain, 1)[0], lstm_outputs(dropped.eval(), 1)[0])


@pytest.mark.parametrize(('value', 'expected'), [
    (None, (256, 256, 256)), ('512,512,512', (512, 512, 512)), (' 384, 512 ,384 ', (384, 512, 384))])
def test_sizes_from_env(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv('LSTM_SIZES', raising=False)
    else:
        monkeypatch.setenv('LSTM_SIZES', value)
    assert sizes_from_env('LSTM_SIZES', (256, 256, 256)) == expected


@pytest.mark.parametrize('value', ['512,512', '512,512,512,512', '512,0,512', '512,abc,512', ''])
def test_sizes_from_env_needs_three_positive_whole_numbers(monkeypatch, value):
    monkeypatch.setenv('LSTM_SIZES', value)
    with pytest.raises(SystemExit, match='LSTM_SIZES'):
        sizes_from_env('LSTM_SIZES', (256, 256, 256))


@pytest.mark.parametrize('bidirectional', [False, True])
def test_padding_does_not_change_a_videos_output(bidirectional):
    """The backward direction must start at each video's last real frame, not at the padding."""
    torch.manual_seed(0)
    model = SignLSTM(10, 4, lstm_sizes=(8, 8, 8), dense_sizes=(8,), bidirectional=bidirectional).to(DEVICE).eval()
    short, long = torch.randn(5, 10), torch.randn(9, 10)
    with torch.no_grad():
        alone = model(short[None].to(DEVICE), torch.tensor([5]))
        padded = torch.zeros(2, 9, 10)
        padded[0, :5], padded[1] = short, long
        batched = model(padded.to(DEVICE), torch.tensor([5, 9]))
    assert torch.allclose(alone[0], batched[0], atol=1e-5)


def test_bidirectional_reads_both_directions():
    torch.manual_seed(0)
    model = SignLSTM(10, 4, lstm_sizes=(8, 6, 5), dense_sizes=(7,), bidirectional=True)
    assert model.bidirectional
    # Each layer passes forward and backward outputs side by side to the next
    assert (model.lstm2.input_size, model.lstm3.input_size) == (16, 12)
    assert model.head[1].in_features == 10  # last forward and backward states joined
    assert 'lstm1.weight_ih_l0_reverse' in model.state_dict()
    x, lengths = torch.randn(3, 6, 10), torch.tensor([6, 4, 2])
    assert model.eval()(x, lengths).shape == (3, 4)


def test_one_direction_by_default():
    model = SignLSTM(10, 4, lstm_sizes=(8, 8, 8), dense_sizes=(8,))
    assert not model.bidirectional
    assert not any('reverse' in name for name in model.state_dict())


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
