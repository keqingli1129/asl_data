"""Download a model snapshot from the Hugging Face Hub.

Gemma 4 is not gated, so no login is needed. For gated or private repos,
provide a token via HF_TOKEN (in the environment or .env) or `hf auth login`.
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

DEFAULT_REPO = "google/gemma-4-E4B-it"
# src/asl_data/download_model.py -> project root
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default=DEFAULT_REPO, help=f"default: {DEFAULT_REPO}")
    parser.add_argument(
        "--local-dir",
        help="where to save the files (default: <project root>/models/<model name>)",
    )
    parser.add_argument("--revision", help="branch, tag or commit to download")
    args = parser.parse_args()

    load_dotenv()
    local_dir = args.local_dir or MODELS_DIR / args.repo_id.split("/")[-1]

    print(f"Downloading {args.repo_id} to {local_dir} ...")
    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=local_dir,
        revision=args.revision,
        token=os.environ.get("HF_TOKEN"),
    )
    print(f"Done: {path}")


if __name__ == "__main__":
    main()
