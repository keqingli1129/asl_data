"""Rename ASL video files from "<id>-<WORD>.mp4" to "<WORD>_<n>.mp4".

Source names look like:
    0006320057552187119-THANK YOU.mp4
    00010630150123391857-CANDY 1.mp4
    0002339698736220086-seedCORN 2.mp4
    0075572779377719446-TIE UP_1.mp4

They become:
    THANK_YOU_1.mp4, CANDY_1.mp4, CORN_1.mp4, TIE_UP_1.mp4, ...

Rules:
- drop the numeric id prefix and the "seed" marker
- drop the trailing variant number (" 2", "_1") and any leading number ("1 DOLLAR")
- spaces become underscores
- every file of the same word is numbered _1, _2, ... in order of the
  original file name

Dry run by default; pass --apply to rename. Every applied rename is written
to a CSV log so it can be reverted with --undo.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# "<digits>-" or the odd float id "4.7299129501965353e-7-"
ID_PREFIX = re.compile(r"^\d+(?:\.\d+)?(?:e-\d+)?-(?P<rest>.+)$")
VARIANT_SUFFIX = re.compile(r"(?<=\S)[ _]\d+$")
# "1 DOLLAR" -> "DOLLAR", "8 HOUR" -> "HOUR"
LEADING_NUMBER = re.compile(r"^\d+[ _]+(?=\S)")
LOG_FIELDS = ("old_name", "new_name")


def asl_word(filename: str) -> str | None:
    """Return the ASL word for a source file name, or None if it doesn't match."""
    path = Path(filename)
    if path.suffix.lower() != ".mp4":
        return None
    m = ID_PREFIX.match(path.stem)
    if not m:
        return None
    word = m.group("rest")
    if word.startswith("seed"):
        word = word[len("seed"):]
    word = VARIANT_SUFFIX.sub("", word.strip())
    word = LEADING_NUMBER.sub("", word)
    word = re.sub(r"[\s_]+", "_", word).strip("_")
    return word or None


def plan_renames(filenames: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """Return ([(old, new), ...], skipped) with duplicates numbered _1, _2, ..."""
    counts: dict[str, int] = defaultdict(int)
    plan: list[tuple[str, str]] = []
    skipped: list[str] = []
    for name in sorted(filenames):
        word = asl_word(name)
        if word is None:
            skipped.append(name)
            continue
        counts[word] += 1
        plan.append((name, f"{word}_{counts[word]}{Path(name).suffix}"))
    return plan, skipped


def _check_conflicts(data_dir: Path, plan: list[tuple[str, str]]) -> list[str]:
    sources = {old for old, _ in plan}
    # Windows file names are case-insensitive
    target_counts = Counter(new.lower() for _, new in plan)
    problems = [f"duplicate target: {t}" for t, n in target_counts.items() if n > 1]
    problems += [
        f"target already exists: {new}"
        for _, new in plan
        if new not in sources and (data_dir / new).exists()
    ]
    return problems


def apply_renames(data_dir: Path, plan: list[tuple[str, str]], log_path: Path) -> int:
    """Rename files, logging each one as it happens. Returns the number renamed."""
    done = 0
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_FIELDS)
        for old, new in plan:
            (data_dir / old).rename(data_dir / new)
            writer.writerow((old, new))
            done += 1
            if done % 5000 == 0:
                f.flush()
                print(f"  renamed {done:,} / {len(plan):,}")
    return done


def undo_renames(data_dir: Path, log_path: Path) -> int:
    with log_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = 0
    for row in reversed(rows):
        src, dst = data_dir / row["new_name"], data_dir / row["old_name"]
        if src.exists() and not dst.exists():
            src.rename(dst)
            done += 1
        else:
            print(f"  skip: {row['new_name']} -> {row['old_name']}", file=sys.stderr)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", nargs="?", default="data", type=Path,
                        help="folder with the .mp4 files (default: data)")
    parser.add_argument("--apply", action="store_true",
                        help="actually rename (default is a dry run)")
    parser.add_argument("--log", type=Path, default=None,
                        help="CSV log path (default: <data_dir>/rename_log.csv)")
    parser.add_argument("--undo", action="store_true",
                        help="revert the renames recorded in the log")
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    log_path: Path = args.log or data_dir / "rename_log.csv"
    if not data_dir.is_dir():
        parser.error(f"not a folder: {data_dir}")

    if args.undo:
        if not log_path.exists():
            parser.error(f"log not found: {log_path}")
        print(f"Reverted {undo_renames(data_dir, log_path):,} files.")
        return 0

    files = [p.name for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]
    plan, skipped = plan_renames(files)
    words = {Path(new).stem.rsplit("_", 1)[0] for _, new in plan}
    print(f"{len(files):,} mp4 files, {len(plan):,} to rename, "
          f"{len(words):,} distinct words, {len(skipped):,} skipped.")
    for old, new in plan[:10]:
        print(f"  {old}  ->  {new}")
    if skipped:
        print("Skipped (name not in <id>-<WORD>.mp4 form):")
        for name in skipped[:10]:
            print(f"  {name}")

    problems = _check_conflicts(data_dir, plan)
    if problems:
        print("Aborting, name conflicts found:", *problems[:20], sep="\n  ", file=sys.stderr)
        return 1

    if not args.apply:
        print("\nDry run only. Re-run with --apply to rename.")
        return 0
    if log_path.exists():
        parser.error(f"log already exists, move it first so it isn't overwritten: {log_path}")

    done = apply_renames(data_dir, plan, log_path)
    print(f"Renamed {done:,} files. Log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
