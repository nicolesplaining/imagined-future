#!/usr/bin/env python3
"""Plot every planned Cosmos 3 trial and the fully paired state-level comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np


def save_figure(figure, stem):
    for extension in ['png', 'pdf']:
        path = stem.with_suffix('.' + extension)
        temporary = path.with_name(path.name + '.partial')
        figure.savefig(temporary, format=extension, dpi=180, bbox_inches='tight')
        temporary.replace(path)
    plt.close(figure)


def comparison_label(name):
    if name == 'self_clamp_minus_native':
        return 'Self clamp vs native'
    family, rest = name.split('_', 1)
    descriptions = {
        'direct_minus_random_candidate': 'direct vs random candidate',
        'direct_minus_action_medoid_direct': 'direct vs action medoid',
        'transfer_minus_random_transfer': 'transfer vs random transfer',
        'transfer_minus_progress_direct': 'transfer vs selected direct',
        'transfer_minus_feasible_direct': 'transfer vs selected direct',
        'transfer_minus_native': 'transfer vs native',
    }
    return ('Progress' if family == 'progress' else 'Progress × feasibility') + ': ' + descriptions.get(rest, rest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.root / 'campaign_protocol.json').read_text())
    analysis_bytes = (args.root / 'analysis.json').read_bytes()
    analysis = json.loads(analysis_bytes)
    output = args.root / 'figures'
    output.mkdir(exist_ok=True)
    arms = ['native', *[f'candidate_{i}' for i in range(len(protocol['candidate_seeds']))],
            'self_clamp', 'progress_transfer', 'feasible_transfer', 'random_transfer']
    labels = ['Native', *[f'Donor {i}' for i in range(len(protocol['candidate_seeds']))],
              'Self\nclamp', 'Progress\ntransfer', 'Feasible\ntransfer', 'Random\ntransfer']
    units = [(task, seed) for task in protocol['tasks_in_order'] for seed in protocol['continuation_seeds']]
    grid = np.full((len(units), len(arms)), -1, dtype=int)
    annotations, row_labels, statuses = {}, [], {}
    for index, (task, seed) in enumerate(units):
        folder = args.root / task
        rows = [json.loads(path.read_text()) for path in folder.glob('task*/summary.json')]
        rows = {row['arm']: row for row in rows if row['seed'] == seed}
        short = re.sub(r'(?<!^)(?=[A-Z])', ' ', task.removesuffix('Task'))
        row_labels.append(f'{short} · seed {seed}' + (' [setup error]' if (folder / 'setup_failure.json').exists() else ''))
        choices = analysis['states'].get(task, {}).get('choices', {})
        for column, arm in enumerate(arms):
            if arm not in rows:
                continue
            row = rows[arm]
            statuses[row['status']] = statuses.get(row['status'], 0) + 1
            grid[index, column] = int(row['success']) if row['status'] == 'complete' else -2
            if row['status'] == 'complete':
                mark = '*' if arm == f"candidate_{choices.get('progress')}" else ''
                if choices.get('feasible') != choices.get('progress') and arm == f"candidate_{choices.get('feasible')}":
                    mark += '+'
                annotations[index, column] = str(row['policy_steps']) + mark
    colors = ['#b178a6', '#e8e8e8', '#d69880', '#5caa8a']
    figure, axis = plt.subplots(figsize=(13.8, max(5, .39 * len(units) + 2.2)))
    axis.imshow(grid, cmap=ListedColormap(colors), norm=BoundaryNorm([-2.5, -1.5, -.5, .5, 1.5], 4), aspect='auto')
    axis.set_xticks(range(len(arms)), labels, fontsize=9)
    axis.set_yticks(range(len(units)), row_labels, fontsize=9)
    for (row, column), value in annotations.items():
        axis.text(column, row, value, ha='center', va='center', fontsize=9)
    axis.set_title('Cosmos 3: all prespecified continuations\nNumbers show executed action steps; success and runtime status are separate', pad=14)
    axis.legend(handles=[Patch(color=color, label=label) for color, label in zip(colors,
                ['Runtime error / excluded', 'Pending or not run', 'Task failure / timeout', 'Task success'], strict=True)],
                loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    figure.text(.02, .015, '* Progress-ranked donor. + Feasibility-ranked donor, when different. Choices were frozen before execution.', fontsize=9)
    figure.tight_layout(rect=(0, .035, 1, 1))
    save_figure(figure, output / 'trial_outcomes')

    comparisons = list(analysis['aggregate'])
    if comparisons:
        figure, axes = plt.subplots(1, 2, sharey=True, figsize=(15, max(4.5, .48 * len(comparisons) + 2.2)))
        for axis, measure, title in zip(axes,
                ['success_difference', 'completion_steps_saved'],
                ['Paired task-success difference', 'Paired completion cost saved (step units)'], strict=True):
            all_values = []
            for index, name in enumerate(comparisons):
                estimate = analysis['aggregate'][name][measure]
                values = [state['comparisons'][name][measure] for state in analysis['states'].values() if name in state['comparisons']]
                all_values.extend(values)
                if estimate['lower'] is not None:
                    axis.plot([estimate['lower'], estimate['upper']], [index, index], color='#395a7f', linewidth=2)
                    all_values.extend([estimate['lower'], estimate['upper']])
                axis.plot(estimate['mean'], index, 'o', color='#395a7f')
                axis.scatter(values, np.full(len(values), index) + .15, s=14, alpha=.4, color='#395a7f')
            axis.axvline(0, color='#999999', linewidth=1, linestyle='--')
            axis.set_title(title)
            axis.set_xlabel('Positive favors the first condition')
            axis.spines[['top', 'right']].set_visible(False)
            bound = 1.05 if measure == 'success_difference' else max(10, np.ceil(max(map(abs, all_values), default=0) * 1.12 / 10) * 10)
            axis.set_xlim(-bound, bound)
        axes[0].set_yticks(range(len(comparisons)), [comparison_label(name) +
            f" (states={analysis['aggregate'][name]['success_difference']['units']})" for name in comparisons], fontsize=9)
        axes[0].invert_yaxis()
        figure.suptitle('Cosmos 3: exploratory paired comparisons\nEvery prespecified continuation seed is required within a state; failures cost the 900-step cap', fontsize=12)
        figure.text(.02, .012, 'Small dots: physical states, after averaging seeds. Bars: descriptive 95% state bootstrap; suppressed for one state. Inference cost differs.', fontsize=9)
        figure.tight_layout(rect=(0, .035, 1, .92))
        save_figure(figure, output / 'paired_effects')
    manifest = {'planned_episodes': len(units) * len(arms), 'observed_statuses': statuses,
                'source_analysis_sha256': hashlib.sha256(analysis_bytes).hexdigest(),
                'renderer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'scope': 'All planned trials, plus comparisons requiring fully paired continuation seeds.'}
    (output / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
