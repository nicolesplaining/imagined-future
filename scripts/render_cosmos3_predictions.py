#!/usr/bin/env python3
"""Render every frozen Cosmos 3 donor prediction, without consulting outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=10)
    args = parser.parse_args()
    if args.fps <= 0 or args.output.suffix != '.mp4':
        parser.error('positive fps and an .mp4 output are required')
    protocol = json.loads((args.state / 'protocol.json').read_text())
    selection_bytes = (args.state / 'selection.json').read_bytes()
    selection = json.loads(selection_bytes)
    if protocol['smoke'] or selection['executed_candidate_outcomes_seen']:
        raise ValueError('only prospective full-study predictions may be displayed')
    count = len(protocol['candidate_seeds'])
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 14)
        small = ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError:
        font = small = ImageFont.load_default()
    columns, width, picture_height, heading_height, top = 2, 384, 316, 48, 68
    rows = (count + columns - 1) // columns
    height = top + rows * (picture_height + heading_height)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview = None
    with tempfile.TemporaryDirectory(prefix='.prediction-render-', dir=args.output.parent) as temporary:
        staged = Path(temporary) / args.output.name
        # Map the uncompressed array so rendering does not retain every video in the heap.
        array_path = Path(temporary) / 'predicted_videos.npy'
        with zipfile.ZipFile(args.state / 'candidates.npz') as archive:
            with archive.open('predicted_videos.npy') as source, array_path.open('wb') as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
        videos = np.load(array_path, mmap_mode='r', allow_pickle=False)
        if (videos.ndim != 5 or videos.shape[0] != count or videos.shape[1] < 2 or
                videos.shape[-1] != 3 or videos.dtype != np.uint8):
            raise ValueError('expected uint8 candidate-by-time RGB videos')
        with imageio.get_writer(str(staged), fps=args.fps, codec='libx264', pixelformat='yuv420p',
                                macro_block_size=1) as writer:
            for frame in range(videos.shape[1]):
                canvas = Image.new('RGB', (width * columns, height), '#fafafa')
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 7), f'{protocol["task"]} | MODEL-PREDICTED videos | frame {frame}/{videos.shape[1] - 1}',
                          fill='#111111', font=font)
                draw.text((8, 28), 'All candidates shown. Scores and choices were frozen before any candidate execution.',
                          fill='#444444', font=small)
                draw.text((8, 46), 'Playback speed is illustrative. Each image retains the wrist and two exterior camera views.',
                          fill='#444444', font=small)
                for candidate in range(count):
                    x, y = (candidate % columns) * width, top + (candidate // columns) * (picture_height + heading_height)
                    scores = selection['scores']
                    label = (f'Candidate {candidate} | progress {scores["progress"][candidate]:g}'
                             f' | feasibility {scores["feasibility"][candidate]:g}')
                    draw.text((x + 6, y + 5), label, fill='#111111', font=small)
                    choices = [name.replace('_', ' ') for name, index in selection['choices'].items() if index == candidate]
                    draw.text((x + 6, y + 24), 'Chosen by: ' + (', '.join(choices) if choices else 'none'),
                              fill='#245977', font=small)
                    picture = ImageOps.contain(Image.fromarray(videos[candidate, frame]), (width, picture_height))
                    canvas.paste(picture, (x + (width - picture.width) // 2,
                                          y + heading_height + (picture_height - picture.height) // 2))
                writer.append_data(np.asarray(canvas))
                if frame == videos.shape[1] // 2:
                    preview = canvas.copy()
        preview.save(staged.with_suffix('.png'))
        metadata = {
            'scope': 'All frozen donor video predictions, not simulator executions. No execution outcomes were read to construct this visualization.',
            'state': args.state.name, 'candidate_seeds': protocol['candidate_seeds'],
            'candidate_order': list(range(count)), 'choices': selection['choices'],
            'scores': {name: selection['scores'][name] for name in ['progress', 'feasibility', 'feasible_progress']},
            'scorer': selection['scores']['model'], 'selection_frozen_at_unix': selection['frozen_at_unix'],
            'selection_sha256': hashlib.sha256(selection_bytes).hexdigest(),
            'source_archive_sha256': file_digest(args.state / 'candidates.npz'),
            'predicted_video_array_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(videos))).hexdigest(),
            'source_shape': list(videos.shape), 'video_frames': videos.shape[1], 'fps': args.fps,
            'playback_time_scope': 'Presentation frame rate, not a claim about simulator or model time in seconds.',
            'video_sha256': file_digest(staged),
            'renderer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        staged.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
        for extension in ['.mp4', '.png', '.json']:
            staged.with_suffix(extension).replace(args.output.with_suffix(extension))
    print(json.dumps({'output': str(args.output), 'candidates': count, 'frames': videos.shape[1]}))


if __name__ == '__main__':
    main()
