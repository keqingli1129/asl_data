"""Extract MediaPipe keypoints from every VIDEO_PATH/WORD_n.mp4 using several processes.

Parallel version of sign_detect.CollectData. It writes the same output:
DATA_PATH/WORD/n.npy (shape (frames, 1662)) per video, plus DATA_PATH/actions.txt
listing the words of the selected videos. Videos already saved are skipped, so a
stopped run can be resumed by running it again.

Usage:
    asl-collect                    # all videos, default number of workers
    asl-collect --workers 12
    asl-collect --max-videos 500   # first 500 videos only (same order as CollectData)
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

from dotenv import load_dotenv

from asl_data.utils.videos import ACTIONS_FILE, list_videos, replace_with_retry


def default_workers() -> int:
    # MediaPipe runs a few threads of its own per process, so one process per
    # core oversubscribes the CPU; half the cores is a good starting point
    return max(1, (os.cpu_count() or 2) // 2)


def _init_worker() -> None:
    import cv2
    cv2.setNumThreads(1)  # parallelism comes from the processes, not OpenCV


def extract_video(job: tuple[str, int, str, str]) -> tuple[str, int, str, int, str | None]:
    """Process one video and save DATA_PATH/WORD/n.npy.

    Returns (word, n, video name, frame count, error message or None).
    """
    import cv2
    import numpy as np

    from asl_data.utils import mediapipe_utils as mpfs

    action, sequence, video, out_file = job
    name = os.path.basename(video)
    try:
        keypoints = []
        cap = cv2.VideoCapture(video)
        try:
            # New Holistic per video so tracking doesn't carry over from the previous clip
            with mpfs.mp_holistic.Holistic(min_detection_confidence=0.5,
                                           min_tracking_confidence=0.5) as holistic:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    _, results = mpfs.mediapipe_detection(frame, holistic)
                    keypoints.append(mpfs.extract_keypoints(results))
        finally:
            cap.release()

        if not keypoints:
            return action, sequence, name, 0, 'no frames read'
        # Save to a temp file, then rename it, so a run stopped midway
        # never leaves a half-written record that would be skipped next time
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        tmp_file = out_file[:-len('.npy')] + '.tmp.npy'
        np.save(tmp_file, np.array(keypoints, dtype='float32'))
        replace_with_retry(tmp_file, out_file)
        return action, sequence, name, len(keypoints), None
    except Exception as e:  # keep the other workers going
        return action, sequence, name, 0, f'{type(e).__name__}: {e}'


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h}h{m:02d}m' if h else f'{m}m{s:02d}s'


def collect(max_videos: int | None = None, workers: int | None = None) -> None:
    load_dotenv()
    data_path = os.getenv('DATA_PATH')
    if not data_path:
        raise SystemExit('DATA_PATH is not set (add it to .env).')
    video_path = os.getenv('VIDEO_PATH', 'data')
    workers = workers or default_workers()
    print(f'Video path: {os.path.abspath(video_path)}')
    print(f'Data path:  {os.path.abspath(data_path)}')

    all_videos = list_videos(video_path)
    videos = all_videos[:max_videos]
    actions = sorted({word for word, _, _ in videos})
    print(f'{len(all_videos)} videos in the video folder, using {len(videos)}')
    print(f'Actions: {len(actions)}')

    os.makedirs(data_path, exist_ok=True)
    with open(os.path.join(data_path, ACTIONS_FILE), 'w', encoding='utf-8') as f:
        f.write('\n'.join(actions) + '\n')

    jobs = []
    for action, sequence, video in videos:
        out_file = os.path.join(data_path, action, f'{sequence}.npy')
        if not os.path.exists(out_file):
            jobs.append((action, sequence, str(video), out_file))
    print(f'{len(videos) - len(jobs)} already collected, {len(jobs)} to do, {workers} workers')
    if not jobs:
        return

    failed = []
    frames = 0
    start = time.monotonic()
    # spawn: fresh processes, no threads inherited from the parent (and same behavior on Windows)
    ctx = mp.get_context('spawn')
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        try:
            for done, (action, sequence, name, n, error) in enumerate(
                    pool.imap_unordered(extract_video, jobs, chunksize=4), start=1):
                if error:
                    failed.append((name, error))
                    print(f'  warning: {name}: {error}')
                frames += n
                elapsed = time.monotonic() - start
                if done % 50 == 0 or done == len(jobs):
                    eta = elapsed / done * (len(jobs) - done)
                    print(f'[{done}/{len(jobs)}] {frames / elapsed:.0f} frames/s, '
                          f'elapsed {format_duration(elapsed)}, ETA {format_duration(eta)}',
                          flush=True)
        except KeyboardInterrupt:
            pool.terminate()
            print('Stopped. Run again to continue where it left off.')
            return

    print(f'Done: {len(jobs) - len(failed)} saved, {len(failed)} failed, '
          f'{format_duration(time.monotonic() - start)}')
    for name, error in failed:
        print(f'  failed: {name}: {error}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--max-videos', type=int, default=None,
                        help='use only the first N videos (default: all)')
    parser.add_argument('--workers', type=int, default=None,
                        help=f'number of processes (default: {default_workers()})')
    args = parser.parse_args()
    collect(max_videos=args.max_videos, workers=args.workers)


if __name__ == '__main__':
    main()
