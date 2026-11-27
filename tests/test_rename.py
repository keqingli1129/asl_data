import pytest

from asl_data.rename import apply_renames, asl_word, main, plan_renames, undo_renames


@pytest.mark.parametrize(
    ("filename", "word"),
    [
        ("4382443608663884-MAINSTREAM.mp4", "MAINSTREAM"),
        ("6684972565361189-CANDY 1.mp4", "CANDY"),
        ("0002339698736220086-seedCORN 2.mp4", "CORN"),
        ("8951638487664362-seedPARANOID.mp4", "PARANOID"),
        ("0006320057552187119-THANK YOU.mp4", "THANK_YOU"),
        ("7177666497527628-RED FACED.mp4", "RED_FACED"),
        ("006961038267404129-I LOVE_YOU.mp4", "I_LOVE_YOU"),
        ("0075572779377719446-TIE UP_1.mp4", "TIE_UP"),
        ("003825657632350765-GET INFORMATION_OUT_OF.mp4", "GET_INFORMATION_OUT_OF"),
        ("013083874100110249-WALK-TIGHTROPE-CL.mp4", "WALK-TIGHTROPE-CL"),
        ("03378217274473827-HURDLE-TRIP 2.mp4", "HURDLE-TRIP"),
        ("00948008484478935-W.H.A.T.mp4", "W.H.A.T"),
        ("123-1 DOLLAR.mp4", "DOLLAR"),
        ("123-seed5 DOLLARS.mp4", "DOLLARS"),
        ("123-8 HOUR.mp4", "HOUR"),
        ("123-9 OCLOCK.mp4", "OCLOCK"),
        ("123-STAY AWAKE_24HRS.mp4", "STAY_AWAKE_24HRS"),
        ("123-CHEW 2_MOUTH.mp4", "CHEW_2_MOUTH"),
        ("4.7299129501965353e-7-seedSOUR.mp4", "SOUR"),
    ],
)
def test_asl_word(filename, word):
    assert asl_word(filename) == word


@pytest.mark.parametrize("filename", ["CANDY_1.mp4", "notes.txt", "123-CANDY.mov"])
def test_asl_word_rejects_non_source_names(filename):
    assert asl_word(filename) is None


def test_plan_numbers_duplicates_from_one_in_name_order():
    plan, skipped = plan_renames(
        ["2-CANDY 2.mp4", "1-CANDY 1.mp4", "3-seedCANDY.mp4", "4-THANK YOU.mp4", "CANDY_1.mp4"]
    )
    assert plan == [
        ("1-CANDY 1.mp4", "CANDY_1.mp4"),
        ("2-CANDY 2.mp4", "CANDY_2.mp4"),
        ("3-seedCANDY.mp4", "CANDY_3.mp4"),
        ("4-THANK YOU.mp4", "THANK_YOU_1.mp4"),
    ]
    assert skipped == ["CANDY_1.mp4"]


def test_apply_and_undo_round_trip(tmp_path):
    originals = ["1-CANDY 1.mp4", "2-CANDY 2.mp4", "3-THANK YOU.mp4"]
    for name in originals:
        (tmp_path / name).write_text(name)
    plan, _ = plan_renames(originals)
    log = tmp_path / "log.csv"

    assert apply_renames(tmp_path, plan, log) == 3
    assert (tmp_path / "CANDY_2.mp4").read_text() == "2-CANDY 2.mp4"
    assert sorted(p.name for p in tmp_path.glob("*.mp4")) == ["CANDY_1.mp4", "CANDY_2.mp4", "THANK_YOU_1.mp4"]

    assert undo_renames(tmp_path, log) == 3
    assert sorted(p.name for p in tmp_path.glob("*.mp4")) == sorted(originals)


def test_main_dry_run_changes_nothing(tmp_path):
    (tmp_path / "1-CANDY 1.mp4").write_text("x")
    assert main([str(tmp_path)]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["1-CANDY 1.mp4"]


def test_main_aborts_when_target_exists(tmp_path):
    (tmp_path / "1-CANDY 1.mp4").write_text("x")
    (tmp_path / "CANDY_1.mp4").write_text("already renamed")
    assert main([str(tmp_path), "--apply"]) == 1
    assert (tmp_path / "1-CANDY 1.mp4").exists()
