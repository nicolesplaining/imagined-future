#!/usr/bin/env python3
"""Render recorded simulator frames from matched capability episodes."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_episode(folder):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["status"] != "complete":
        raise ValueError(f"only completed episodes may be rendered: {folder}")
    frames = {}
    for query in sorted(folder.glob("query_*")):
        selection = json.loads((query / "selection.json").read_text())
        execution = json.loads((query / "execution.json").read_text())
        start = selection["policy_step"]
        with np.load(query / "execution.npz", allow_pickle=False) as data:
            stride = int(data["frame_stride"])
            for index, array in enumerate(data["primary_frames"]):
                frames[start + stride * index] = np.asarray(array, dtype=np.uint8).copy()
            frames[start + execution["executed_steps"]] = np.asarray(data["endpoint_primary"], dtype=np.uint8).copy()
    if not frames or max(frames) != summary["policy_steps"]:
        raise ValueError(f"incomplete executed frame sequence: {folder}")
    return summary, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--step-stride", type=int, default=4)
    args = parser.parse_args()
    if args.fps <= 0 or args.step_stride < 1:
        parser.error("fps and step stride must be positive")
    episodes = [read_episode(folder) for folder in args.episodes]
    keys = {(s["task_id"], s["initial_state_index"], s["seed"], s["initial_state_digest"]) for s, _ in episodes}
    if len(keys) != 1:
        raise ValueError("comparisons must share task, initial state, policy seed, and physical-state digest")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
        small = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = small = ImageFont.load_default()
    maximum = max(summary["policy_steps"] for summary, _ in episodes)
    schedule = list(range(0, maximum + 1, args.step_stride))
    if schedule[-1] != maximum:
        schedule.append(maximum)
    width, height = 256 * len(episodes), 352
    timeline = [np.array(sorted(frames)) for _, frames in episodes]
    preview = None
    with imageio.get_writer(str(args.output), fps=args.fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1) as writer:
        for step in schedule:
            canvas = Image.new("RGB", (width, height), "#fafafa")
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 8), f"Executed simulator rollouts | action step {step}", fill="#111111", font=font)
            for column, ((summary, frames), times) in enumerate(zip(episodes, timeline, strict=True)):
                index = int(np.searchsorted(times, step, side="right") - 1)
                shown = int(times[max(0, index)])
                x = 256 * column
                draw.text((x + 8, 35), summary["arm"], fill="#111111", font=font)
                draw.text((x + 8, 55), f"Task {summary['task_id']} · init {summary['initial_state_index']} · seed {summary['seed']}",
                          fill="#444444", font=small)
                canvas.paste(Image.fromarray(frames[shown]).resize((256, 256)), (x, 76))
                finished = step >= summary["policy_steps"]
                status = ("SUCCESS" if summary["success"] else "TIMEOUT / FAILURE") if finished else "RUNNING"
                draw.text((x + 8, 334), f"{status} · recorded step {shown}", font=small,
                          fill="#166144" if finished and summary["success"] else "#444444")
            writer.append_data(np.asarray(canvas))
            if step >= maximum // 2 and preview is None:
                preview = canvas.copy()
    preview.save(args.output.with_suffix(".png"))
    metadata = {
        "scope": "Actual executed simulator camera frames; final frame held after each episode ends.",
        "episodes": [str(p) for p in args.episodes], "fps": args.fps, "action_step_stride": args.step_stride,
        "frames": len(schedule), "maximum_action_steps": maximum,
        "video_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "initial_state_digest": episodes[0][0]["initial_state_digest"],
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
