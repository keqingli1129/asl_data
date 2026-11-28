"""Video file helpers shared by sign_detect and collect_parallel.

Kept free of torch/mediapipe imports so worker processes start quickly.
"""

import os
import re
import time
from pathlib import Path

VIDEO_NAME = re.compile(r'(?P<word>.+)_(?P<n>\d+)\.mp4')
ACTIONS_FILE = 'actions.txt'


def list_videos(video_path):
    """Return [(WORD, n, path), ...] for every video_path/WORD_n.mp4, sorted by word then n."""
    videos = []
    for p in Path(video_path).glob('*.mp4'):
        m = VIDEO_NAME.fullmatch(p.name)  # NO_BIG_DEAL_1.mp4 -> word NO_BIG_DEAL, not NO
        if m:
            videos.append((m.group('word'), int(m.group('n')), p))
    return sorted(videos)


def replace_with_retry(src, dst, attempts=10):
    """os.replace, retrying while Windows briefly locks a new file.

    Antivirus, the search indexer or the editor's file watcher can hold a
    just-written file open for a moment, which makes the rename fail with
    "Access is denied".
    """
    for attempt in range(1, attempts + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(0.5 * attempt)
