#!/usr/bin/env python3
"""Render the obstruction evidence and the conditional recovery pilot separately."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import numpy as np


LABELS = {
    'native': 'Native policy',
    'hold_gripper': 'Hold grasp longer',
    'deeper_hold': 'Hold + move deeper',
    'future_self': 'Self-future control',
    'future_placement': 'Placement future',
}


def goal_parts(snapshot):
    return {p['predicate']: p for p in snapshot['predicates']}


def tilt_degrees(quaternion):
    q = np.asarray(quaternion, dtype=float)
    q /= np.linalg.norm(q)
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1))))


def save_figure(figure, stem):
    for suffix in ['png', 'pdf']:
        figure.savefig(stem.with_suffix('.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(figure)


def archived_diagnosis(source, output):
    rows = []
    for path in sorted(source.rglob('summary.json')):
        summary = json.loads(path.read_text())
        if summary.get('status') != 'complete':
            continue
        final = goal_parts(summary['final_predicates'])
        placement_path = path.parent / 'query_011/execution.json'
        placement = goal_parts(json.loads(placement_path.read_text())['endpoint'])
        bowl, drawer = placement['in']['arguments']
        rows.append({
            'seed': summary['seed'], 'arm': summary['arm'], 'success': summary['success'],
            'bowl_inside': final['in']['value'], 'drawer_closed': final['close']['value'],
            'final_drawer_gap_mm': max(0, -1000 * final['close']['arguments'][0]['joints']['qpos'][0][0]),
            'placement_tilt_degrees': tilt_degrees(bowl['quaternion']),
            'placement_relative_position': (np.asarray(bowl['position']) - drawer['position']).tolist(),
            'summary_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'placement_execution_sha256': hashlib.sha256(placement_path.read_bytes()).hexdigest(),
        })
    groups = {}
    for success, label in [(False, 'failed'), (True, 'succeeded')]:
        selected = [r for r in rows if r['success'] == success]
        groups[label] = {'episodes': len(selected), 'bowl_inside': sum(r['bowl_inside'] for r in selected)}
        for field in ['final_drawer_gap_mm', 'placement_tilt_degrees']:
            groups[label][field + '_min_median_max'] = np.quantile([r[field] for r in selected], [0, .5, 1]).tolist()
    report = {'scope': 'Retrospective association across the prior campaign; paired methods and seeds are not independent population samples.',
              'placement_query': 11, 'groups': groups, 'records': rows}
    (output / 'archived_placement_report.json').write_text(json.dumps(report, indent=2) + '\n')
    figure, axis = plt.subplots(figsize=(7, 4.4))
    for success, color, label in [(False, '#b34c46', 'Task failed'), (True, '#287d74', 'Task succeeded')]:
        selected = [r for r in rows if r['success'] == success]
        axis.scatter([r['placement_tilt_degrees'] for r in selected],
                     [r['final_drawer_gap_mm'] for r in selected], c=color, alpha=.65, label=f'{label} (n={len(selected)})')
    axis.set(xlabel='Bowl tilt after placement, before closing (degrees)', ylabel='Final drawer opening (mm)',
             title='The bowl can be inside but still obstruct closure')
    axis.legend(frameon=False); axis.spines[['top', 'right']].set_visible(False)
    figure.tight_layout(); save_figure(figure, output / 'placement_association')


def physics_diagnosis(root):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    cases = []
    for axis, seed in zip(axes, [5003, 5011]):
        for intervention, color, label in [('none', '#b34c46', 'Original bowl pose'),
                                            ('remove_bowl', '#5684ae', 'Bowl moved out'),
                                            ('seat_bowl', '#287d74', 'Bowl seated flat')]:
            folder = 'contact_replay' if intervention == 'none' else 'physics_controls'
            path = root / folder / f'seed{seed}_{intervention}/contacts.json'
            data = json.loads(path.read_text()); records = data['records']
            axis.plot([r['step'] for r in records], [-1000 * r['drawer_qpos'] for r in records], color=color, label=label)
            parts = goal_parts(data['final_goals'])
            cases.append({'seed': seed, 'intervention': intervention,
                          'drawer_closed': parts['close']['value'], 'bowl_inside': parts['in']['value'],
                          'task_success': data['replayed_success'],
                          'preintervention_replay_error': data['maximum_preintervention_drawer_replay_error'],
                          'evidence': str(path.relative_to(root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        axis.axvline(224, color='#444444', ls=':', lw=1); axis.axhline(0, color='#999999', lw=.6)
        axis.set(xlim=(190, 280), xlabel='Action step', title=f'Diagnostic failure, seed {seed}')
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Drawer opening (mm)'); axes[1].legend(frameon=False, fontsize=9)
    figure.suptitle('Same recorded robot pushes; change only the bowl pose at step 224')
    figure.text(.5, .01, 'Privileged simulator diagnostics establish obstruction. They are not policy capability improvements.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .05, 1, .96)); save_figure(figure, root / 'obstruction_diagnosis')
    (root / 'contact_control_report.json').write_text(json.dumps({'scope': 'Privileged physics diagnostics only.', 'cases': cases}, indent=2) + '\n')


def pilot_media(root, report):
    from PIL import Image, ImageDraw, ImageFont
    import imageio.v2 as imageio
    protocol = json.loads((root / 'pilot/pilot_protocol.json').read_text())['design']
    rows = {(r['seed'], r['arm']): r for r in report['outcomes']}
    seeds = [s for s in protocol['source_seeds'] if any(key[0] == s for key in rows)]
    arms = protocol['arms']; effects = []
    for seed in seeds:
        base = root / f'pilot/rollouts/task3_init43_seed{seed}_native/query_009'
        if not (base / 'execution.npz').exists(): continue
        with np.load(base / 'predictions.npz') as d: native_actions = d['environment_actions'].copy()
        with np.load(base / 'execution.npz') as d: native_y = float(d['endpoint_proprio'][3])
        for arm in arms:
            if (seed, arm) not in rows: continue
            folder = root / f'pilot/rollouts/task3_init43_seed{seed}_{arm}'
            if not (folder / 'query_009/execution.npz').exists(): continue
            with np.load(folder / 'query_009/predictions.npz') as d:
                actions = d['environment_actions'].copy()
            with np.load(folder / 'query_009/execution.npz') as d: endpoint_y = float(d['endpoint_proprio'][3])
            trajectory = []
            for path in sorted(folder.glob('query_*/execution.json')):
                execution = json.loads(path.read_text()); parts = goal_parts(execution['endpoint'])
                trajectory.append({'query': int(path.parent.name.split('_')[1]),
                                   'bowl_tilt_degrees': tilt_degrees(parts['in']['arguments'][0]['quaternion']),
                                   'drawer_gap_mm': max(0, -1000 * parts['close']['arguments'][0]['joints']['qpos'][0][0])})
            effects.append({'seed': seed, 'arm': arm, 'success': rows[seed, arm].get('success'),
                            'first_chunk_action_l2_from_native': float(np.linalg.norm(actions-native_actions)),
                            'first_chunk_closed_gripper_steps': int((actions[:, 6] > 0).sum()),
                            'first_chunk_endpoint_y_change_from_native_mm': 1000*(endpoint_y-native_y),
                            'trajectory': trajectory})
    (root / 'intervention_effects.json').write_text(json.dumps({'scope': 'Post-execution manipulation checks, never used to select interventions.', 'records': effects}, indent=2) + '\n')
    figure, axis = plt.subplots(figsize=(8.2, 4.7))
    for y, arm in enumerate(arms):
        for x, seed in enumerate(seeds):
            row = rows.get((seed, arm)); complete = row and row['status'] == 'complete'
            color = ('#287d74' if row['success'] else '#b34c46') if complete else '#e2e5e7'
            axis.add_patch(plt.Rectangle((x-.45, y-.4), .9, .8, color=color))
            axis.text(x, y, ('Success' if row['success'] else 'Failure') if complete else 'Unknown' if row else 'Not run',
                      ha='center', va='center', color='white' if complete else '#555555', fontsize=10)
    axis.set(xlim=(-.6, len(seeds)-.4), ylim=(len(arms)-.4, -.6))
    axis.set_yticks(range(len(arms)), [LABELS[a] for a in arms]); axis.set_xticks(range(len(seeds)), [str(s) for s in seeds])
    axis.set_xlabel('Archived failed native trajectory seed'); axis.tick_params(length=0)
    for spine in axis.spines.values(): spine.set_visible(False)
    if len(seeds) > 2: axis.axvline(1.5, color='#333333', ls=':', lw=1)
    axis.set_title('Conditional recovery: screen first two states, retain only promising variants', pad=12)
    figure.text(.5, .01, 'One chunk at step 144, then native continuation. Original 520-step budget.\nSmall adaptive pilot; these are not population success-rate estimates.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .1, 1, 1)); save_figure(figure, root / 'pilot_comparison')
    media = root / 'media'; media.mkdir(exist_ok=True)
    (media / 'playback.json').write_text(json.dumps({
        'frames_per_second': 10, 'action_steps_between_frames': 4,
        'alignment': 'Shared action-step axis from the branch at step 144.',
        'terminal_frames': 'The last observed frame is held after termination; it is labeled explicitly.',
        'scope': 'Visualization playback is accelerated and does not represent wall-clock inference time.'
    }, indent=2) + '\n')
    font = ImageFont.truetype(findfont('DejaVu Sans'), 14)
    for seed in seeds:
        tracks = {}
        for arm in arms:
            folder = root / f'pilot/rollouts/task3_init43_seed{seed}_{arm}'
            if (seed, arm) not in rows: continue
            frames = {}
            for path in sorted(folder.glob('query_*/execution.npz')):
                execution = json.loads(path.with_suffix('.json').read_text())
                selection = json.loads((path.parent / 'selection.json').read_text())
                with np.load(path) as d:
                    for i, frame in enumerate(d['primary_frames']):
                        frames[selection['policy_step'] + i * int(d['frame_stride'])] = frame.copy()
                    frames[selection['policy_step'] + execution['executed_steps']] = d['endpoint_primary'].copy()
            if frames: tracks[arm] = frames
        if not tracks: continue
        maximum = max(max(track) for track in tracks.values())
        with imageio.get_writer(media / f'seed{seed}_placement_recovery.mp4', fps=10, codec='libx264', quality=7) as writer:
            for step in range(protocol['branch_step'], maximum + 4, 4):
                canvas = Image.new('RGB', (256 * len(tracks), 336), '#f5f6f7'); draw = ImageDraw.Draw(canvas)
                for index, (arm, track) in enumerate(tracks.items()):
                    available = [s for s in track if s <= step]; shown = max(available) if available else min(track)
                    x = index * 256; draw.text((x+8, 8), LABELS[arm], font=font, fill='#172b3a')
                    draw.text((x+8, 28), f'Seed {seed} | action step {shown}', font=font, fill='#172b3a')
                    canvas.paste(Image.fromarray(track[shown].astype(np.uint8)), (x, 54))
                    if step >= max(track):
                        row = rows[seed, arm]; label = 'SUCCESS' if row.get('success') else 'FAILURE' if row['status']=='complete' else row['status'].upper()
                        draw.text((x+8, 314), label + ' | final frame held', font=font, fill='#287d74' if row.get('success') else '#b34c46')
                writer.append_data(np.asarray(canvas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path); parser.add_argument('--archive', type=Path)
    parser.add_argument('--skip-pilot', action='store_true'); args = parser.parse_args()
    physics_diagnosis(args.root)
    if args.archive: archived_diagnosis(args.archive, args.root)
    if not args.skip_pilot:
        report = json.loads((args.root / 'pilot/pilot_results.json').read_text())
        if report['status'] != 'finished' or not report['audit']['passed']:
            raise ValueError('a finished, audited pilot is required')
        pilot_media(args.root, report)


if __name__ == '__main__': main()
