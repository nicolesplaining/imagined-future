"""A frozen visual ranking interface that cannot inspect simulator outcomes."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROMPT = """Evaluate short-horizon predicted robot futures for the stated manipulation task.
The first row shows the CURRENT external and wrist camera images. Every subsequent
row is an alternative PREDICTED future, with the same two camera views. Candidates
are independently sampled predictions, not actual executions. Do not assume any
candidate succeeds. Score each labeled candidate from visible evidence only:
progress: 0-100, how much closer its depicted scene is to fulfilling the instruction,
including useful approach/grasp/alignment stages and preservation of completed goals;
feasibility: 0-100, physical plausibility of the transition from the current scene,
with consistent object identity, reasonable robot motion, and no teleportation.
Use the instruction's specific object relationships, not image aesthetics or amount
of motion. If the scene is ambiguous, assign similar scores. Return JSON containing
only a candidates list, each with integer id, progress, feasibility. No explanations.
Task: """


def ranking_montage(current: dict, futures: list[dict], order: np.ndarray) -> Image.Image:
    width, height, label_height = 256, 256, 24
    canvas = Image.new("RGB", (width * 2, (height + label_height) * (1 + len(futures))), "white")
    draw = ImageDraw.Draw(canvas)
    rows = [("CURRENT: external | wrist", current["primary_image"], current["wrist_image"])]
    for shown, original in enumerate(order):
        future = futures[int(original)]
        rows.append((f"Candidate {shown}: external | wrist", future["future_image"], future["future_wrist_image"]))
    for row, (label, primary, wrist) in enumerate(rows):
        y = row * (height + label_height)
        draw.text((4, y + 5), label, fill="black")
        for column, array in enumerate((primary, wrist)):
            canvas.paste(Image.fromarray(np.asarray(array, dtype=np.uint8)).resize((width, height)),
                         (column * width, y + label_height))
    return canvas


class VisionFutureRanker:
    def __init__(self, *, model="gpt-4.1-mini-2025-04-14", max_requests=2000):
        self.model, self.max_requests, self.requests = model, max_requests, 0

    def rank(self, current, futures, instruction, *, seed, output_dir: Path):
        order = np.random.default_rng(seed).permutation(len(futures))
        montage = ranking_montage(current, futures, order)
        return self.rank_montage(montage, order, PROMPT + instruction, output_dir=output_dir)

    def rank_montage(self, montage, order, prompt, *, output_dir: Path):
        """Score a frozen contact sheet; the API receives images and instruction only."""
        if self.requests >= self.max_requests:
            raise RuntimeError("vision ranker request limit reached")
        key_path = os.environ.get("OPENAI_API_KEY_FILE")
        key = Path(key_path).read_text().strip() if key_path else os.environ["OPENAI_API_KEY"]
        output_dir.mkdir(parents=True, exist_ok=True)
        montage.save(output_dir / "ranker_input.png")
        buffer = io.BytesIO()
        montage.save(buffer, format="PNG")
        request_body = {
            "model": self.model, "temperature": 0, "max_tokens": 350,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
                    "detail": "high",
                }},
            ]}],
        }
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions", data=json.dumps(request_body).encode(),
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        for attempt in range(3):
            self.requests += 1
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    payload = json.load(response)
                break
            except urllib.error.HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise RuntimeError(f"vision ranker HTTP {error.code}") from None
                time.sleep(2 ** attempt)
        (output_dir / "ranker_response.json").write_text(json.dumps(payload, indent=2))
        entries = json.loads(payload["choices"][0]["message"]["content"])["candidates"]
        if len(entries) != len(order) or sorted(e["id"] for e in entries) != list(range(len(order))):
            raise ValueError("ranker must return each candidate exactly once")
        progress, feasibility = np.zeros(len(order)), np.zeros(len(order))
        for entry in entries:
            original = int(order[entry["id"]])
            for name, target in (("progress", progress), ("feasibility", feasibility)):
                value = float(entry[name])
                if not np.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError("ranker score outside [0, 100]")
                target[original] = value
        return {
            "progress": progress.tolist(), "feasibility": feasibility.tolist(),
            "feasible_progress": (progress * feasibility / 100).tolist(),
            "display_order": order.tolist(), "model": self.model,
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "usage": payload.get("usage"), "request_id": payload.get("id"),
        }
