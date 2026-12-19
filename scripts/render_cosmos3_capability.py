#!/usr/bin/env python3
"""Render matched, completed Cosmos 3 simulator rollouts with explicit frame times."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def read_episode(folder, first_image):
    summary = json.loads((folder / 'summary.json').read_text())
    if summary['status'] != 'complete':
        raise ValueError(f'only complete episodes may be rendered: {folder.name}')
    frames = {0: np.asarray(first_image, dtype=np.uint8)}
    steps = 0
    for query in sorted(folder.glob('query_*')):
        record = json.loads((query / 'execution.json').read_text())
        with np.load(query / 'execution.npz', allow_pickle=False) as data:
            if 'frame_steps' not in data:
                raise ValueError('explicit frame timestamps are required')
            times = data['frame_steps']
            if len(times) != len(data['frames']) or np.any(np.diff(times) <= 0):
                raise ValueError('frame times are not aligned with recorded images')
            for step, frame in zip(times, data['frames'], strict=True):
                if not steps < step <= record['total_steps'] or int(step) in frames:
                    raise ValueError('invalid or duplicate frame time')
                frames[int(step)] = np.asarray(frame, dtype=np.uint8).copy()
            steps += len(data['actions'])
            if steps != record['total_steps']:
                raise ValueError('executed action count differs from recorded total')
    if steps != summary['policy_steps']:
        raise ValueError('executed action count differs from episode length')
    return summary, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=10)
    parser.add_argument('--step-stride', type=int, default=4)
    args = parser.parse_args()
    if args.fps <= 0 or args.step_stride < 1:
        parser.error('fps and step stride must be positive')
    protocol = json.loads((args.state / 'protocol.json').read_text())
    if protocol['smoke'] or args.seed not in protocol['continuation_seeds']:
        raise ValueError('render a prespecified continuation seed from the full study')
    selection = json.loads((args.state / 'selection.json').read_text())
    selection_sha = hashlib.sha256((args.state / 'selection.json').read_bytes()).hexdigest()
    selected = selection['choices']['progress']
    arms = ['native', f'candidate_{selected}', 'progress_transfer', 'random_transfer']
    labels = ['Native recipient', f'Selected direct: candidate {selected}',
              f'Selected future transfer: {selected}', f'Random future transfer: {selection["choices"]["random"]}']
    with np.load(args.state / 'initial_request.npz', allow_pickle=False) as data:
        current = data['observation/image']
    folders = [args.state / f'task{protocol["task_id"]}_init{protocol["environment_seed"]}_seed{args.seed}_{arm}'
               for arm in arms]
    episodes = [read_episode(folder, current) for folder in folders]
    for summary, _ in episodes:
        if (summary['seed'] != args.seed or summary['selection_sha256'] != selection_sha or
                summary['task_id'] != protocol['task_id'] or summary['initial_state_index'] != protocol['environment_seed']):
            raise ValueError('episodes do not share the frozen state, selection, and continuation seed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 14)
        small = ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError:
        font = small = ImageFont.load_default()
    maximum = max(row['policy_steps'] for row, _ in episodes)
    schedule = sorted(set([*range(0, maximum + 1, args.step_stride), maximum]))
    timelines = [np.array(sorted(frames)) for _, frames in episodes]
    preview = None
    with imageio.get_writer(str(args.output), fps=args.fps, codec='libx264', pixelformat='yuv420p', macro_block_size=1) as writer:
        for step in schedule:
            canvas = Image.new('RGB', (1280, 380), '#fafafa')
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 8), f'{protocol["task"]} | executed action step {step} | continuation seed {args.seed}', fill='#111111', font=font)
            draw.text((8, 30), 'Recorded simulator frames. Terminal reset images omitted; last available frame held.', fill='#444444', font=small)
            for column, ((summary, frames), times, label) in enumerate(zip(episodes, timelines, labels, strict=True)):
                shown = int(times[np.searchsorted(times, step, side='right') - 1])
                x = column * 320
                draw.text((x + 8, 53), label, fill='#111111', font=font)
                picture = ImageOps.contain(Image.fromarray(frames[shown]), (320, 270))
                canvas.paste(picture, (x + (320 - picture.width) // 2, 78 + (270 - picture.height) // 2))
                finished = step >= summary['policy_steps']
                status = ('SUCCESS' if summary['success'] else 'TIMEOUT / FAILURE') if finished else 'RUNNING'
                draw.text((x + 8, 357), f'{status} | recorded step {shown}', font=small, fill='#166144' if finished and summary['success'] else '#444444')
            writer.append_data(np.asarray(canvas))
            if preview is None and step >= maximum // 2:
                preview = canvas.copy()
    preview.save(args.output.with_suffix('.png'))
    report = {'scope': 'Executed simulator rollouts, not imagined videos; displayed in matched action-step time.',
              'terminal_image_rule': 'Auto-reset terminal frames omitted; last recorded preterminal image held.',
              'state': args.state.name, 'continuation_seed': args.seed, 'selection_sha256': selection_sha,
              'arms': arms, 'fps': args.fps, 'action_step_stride': args.step_stride,
              'video_frames': len(schedule), 'episodes': [row for row, _ in episodes],
              'video_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'frames': len(schedule), 'arms': arms}))


if __name__ == '__main__':
    main()
