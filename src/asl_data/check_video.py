"""Inspect one ASL video: metadata, actual decoded frame count, and a preview of sampled frames.

Usage:
    uv run python -m asl_data.check_video                    # first .mp4 in data/
    uv run python -m asl_data.check_video data/CANDY_1.mp4   # a specific file
    uv run python -m asl_data.check_video --samples 12 --out preview.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def read_frames(path: Path) -> tuple[dict, list[np.ndarray]]:
    """Return (metadata reported by the file, every decoded frame in order)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "reported_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec": int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", "replace"),
    }
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return info, frames


def sample_indices(n_frames: int, n_samples: int) -> list[int]:
    """Evenly spaced frame indices, first and last included."""
    if n_frames == 0:
        return []
    return sorted({int(round(i)) for i in np.linspace(0, n_frames - 1, min(n_samples, n_frames))})


def make_preview(frames: list[np.ndarray], indices: list[int], thumb_width: int = 240) -> np.ndarray:
    """Put the sampled frames side by side in a grid, each labelled with its frame number."""
    thumbs = []
    for i in indices:
        frame = frames[i]
        scale = thumb_width / frame.shape[1]
        thumb = cv2.resize(frame, (thumb_width, int(frame.shape[0] * scale)))
        cv2.putText(thumb, f"#{i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(thumb, f"#{i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        thumbs.append(thumb)
    cols = min(4, len(thumbs))
    blank = np.zeros_like(thumbs[0])
    thumbs += [blank] * (-len(thumbs) % cols)
    rows = [np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)]
    return np.vstack(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect one ASL video and preview its frames.")
    parser.add_argument("video", nargs="?", type=Path, help="video file (default: first .mp4 in data/)")
    parser.add_argument("--samples", type=int, default=8, help="number of frames to preview (default: 8)")
    parser.add_argument("--out", type=Path, default=Path("frame_preview.png"), help="preview image path")
    args = parser.parse_args(argv)

    path = args.video or next(iter(sorted(Path("data").glob("*.mp4"))), None)
    if path is None or not path.exists():
        parser.error("no video found; pass a path or put .mp4 files in data/")

    info, frames = read_frames(path)
    n = len(frames)
    print(f"File:       {path}  ({path.stat().st_size / 1024:.0f} KB)")
    print(f"Resolution: {info['width']} x {info['height']}")
    print(f"Codec:      {info['codec']}")
    print(f"FPS:        {info['fps']:.2f}")
    print(f"Frames:     {n} decoded (file reports {info['reported_frames']})")
    if info["fps"]:
        print(f"Duration:   {n / info['fps']:.2f} s")
    if n == 0:
        print("No frames could be decoded.")
        return 1

    indices = sample_indices(n, args.samples)
    brightness = [float(frames[i].mean()) for i in indices]
    print(f"Sampled:    frames {indices}")
    print(f"Brightness: {[round(b, 1) for b in brightness]}  (0 = black, 255 = white)")
    # sign_detect's model takes 30-frame sequences
    print(f"30-frame windows: {'yes' if n >= 30 else 'NO'} ({n} frames)")

    cv2.imwrite(str(args.out), make_preview(frames, indices))
    print(f"Preview:    {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
