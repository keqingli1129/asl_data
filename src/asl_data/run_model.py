"""Load a downloaded model from models/ and generate a reply to a prompt.

The 4 GB laptop GPU can't hold the whole model, so by default layers that
don't fit are kept in system RAM (slower, but it runs). Use --device cpu to
skip the GPU entirely.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, TextStreamer
from transformers.video_utils import VideoMetadata

from asl_data.download_model import DEFAULT_REPO, MODELS_DIR

DEFAULT_MODEL_DIR = MODELS_DIR / DEFAULT_REPO.split("/")[-1]
TEXT_PROMPT = "In one sentence, what is American Sign Language?"
VIDEO_PROMPT = (
    "This video shows a person signing a single word in American Sign Language. "
    "What word are they signing? Give your best guess for the English word first, "
    "then briefly describe the handshape and movement you see."
)


def load(model_dir, device: str, gpu_mem: str):
    processor = AutoProcessor.from_pretrained(model_dir)
    if device == "cpu" or not torch.cuda.is_available():
        kwargs = {"device_map": "cpu"}
    else:
        # Fill the GPU up to gpu_mem, put the remaining layers in RAM
        kwargs = {"device_map": "auto", "max_memory": {0: gpu_mem, "cpu": "48GiB"}}
    model = AutoModelForMultimodalLM.from_pretrained(model_dir, dtype=torch.bfloat16, **kwargs)
    model.eval()
    return processor, model


def read_video(path):
    """Decode all frames with OpenCV.

    transformers' own video loading needs torchcodec (plus FFmpeg DLLs on
    Windows); OpenCV is already installed, so decode here and pass the frames
    with their fps so Gemma gets correct frame timestamps.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Can't open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    video = np.stack(frames)  # (frames, height, width, 3)
    metadata = VideoMetadata(
        total_num_frames=len(frames),
        fps=fps,
        height=video.shape[1],
        width=video.shape[2],
        duration=len(frames) / fps,
        video_backend="opencv",
    )
    return video, metadata


def generate(
    processor, model, prompt: str, max_new_tokens: int, thinking: bool, video=None
) -> str:
    content = [{"type": "text", "text": prompt}]
    if video:
        # Gemma expects media before the text
        content.insert(0, {"type": "video"})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    media = {}
    if video:
        frames, metadata = read_video(video)
        media = {"videos": [frames], "video_metadata": [metadata]}
    inputs = processor(text=text, return_tensors="pt", **media).to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    streamer = TextStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer
        )
    new_tokens = outputs[0][input_len:]
    return processor.decode(new_tokens, skip_special_tokens=True), len(new_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prompt", nargs="?", help="default depends on whether --video is given")
    parser.add_argument("--video", help="video file to ask about, e.g. data/CRY_52.mp4")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help=f"default: {DEFAULT_MODEL_DIR}")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--gpu-mem", default="3GiB", help="GPU memory to use for weights (default: 3GiB)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--thinking", action="store_true", help="enable reasoning mode")
    args = parser.parse_args()
    if args.prompt is None:
        args.prompt = VIDEO_PROMPT if args.video else TEXT_PROMPT

    t0 = time.perf_counter()
    processor, model = load(args.model_dir, args.device, args.gpu_mem)
    print(f"Loaded {args.model_dir} in {time.perf_counter() - t0:.0f}s")

    if args.video:
        print(f"\n[video: {args.video}]")
    print(f"\n> {args.prompt}\n")
    t0 = time.perf_counter()
    _, n_tokens = generate(
        processor, model, args.prompt, args.max_new_tokens, args.thinking, args.video
    )
    elapsed = time.perf_counter() - t0
    print(f"\n[{n_tokens} tokens in {elapsed:.0f}s, {n_tokens / elapsed:.2f} tok/s]")


if __name__ == "__main__":
    main()
