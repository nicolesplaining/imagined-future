#!/usr/bin/env python3
"""Render fixed-state capability results without pooling calibration trials."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    'native': 'Native policy',
    'random5': 'Random candidate (5)',
    'value4': 'Best-value action (4)',
    'value5': 'Best-value action (5)',
    'self_clamp': 'Reinsert own full future',
    'value4_wrist': 'Insert best-value wrist future',
    'random4_wrist': 'Insert random wrist future',
    'random2': 'Random candidate (2)',
    'value2': 'Best-value action (2)',
    'self_refine2': 'Reinsert own future (2 generations)',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--action-budget', type=int, default=520)
    args = parser.parse_args()
    if args.action_budget < 1:
        parser.error('action budget must be positive')
    content = args.report.read_bytes()
    report = json.loads(content)
    if report['status'] != 'complete':
        raise ValueError('final comparison figure requires every prescribed trial to be complete')
    conditions = report['conditions']
    if not conditions:
        raise ValueError('report has no evaluated conditions')
    compact = {
        key: report[key] for key in ['scope', 'status', 'limitations',
                                     'planned_evaluation_trials', 'completed_evaluation_trials']
    }
    compact.update(conditions=conditions, method_labels=LABELS, action_budget=args.action_budget,
                   source_report_sha256=hashlib.sha256(content).hexdigest(),
                   plotter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'method_comparison.json').write_text(
        json.dumps(compact, indent=2, allow_nan=False) + '\n')

    figure, axes = plt.subplots(1, len(conditions), squeeze=False,
                               figsize=(7.8 * len(conditions), 5.4))
    for axis, group in zip(axes.flat, conditions):
        condition = group['condition']
        arms = list(group['arms'])
        for index, arm in enumerate(arms):
            row = group['arms'][arm]
            if row['completed'] != row['planned'] or row['errors']:
                raise ValueError('final figure cannot include missing or error outcomes')
            rate = row['success_rate']
            lower, upper = row['conditional_wilson_95ci']
            color = '#2b6085' if arm == 'native' else '#6f9c99'
            axis.barh(index, rate, height=.58, color=color, alpha=.9)
            # Boundary intervals can differ from zero or one by roundoff.
            axis.errorbar(rate, index, xerr=np.maximum(0., [[rate-lower], [upper-rate]]),
                          fmt='none', color='#25313d', capsize=3, linewidth=1)
            axis.text(1.03, index, f"{row['successes']}/{row['planned']}",
                      ha='left', va='center', fontsize=10)
        task_name = {3: 'Bowl in drawer, then close', 8: 'Both moka pots on stove'}.get(
            condition['task_id'], f"Task {condition['task_id']}")
        axis.set_title(f"{task_name}\nInitial state {condition['initial_state_index']} · {len(group['seeds'])} fresh seeds",
                       fontsize=12, pad=14)
        axis.set_yticks(range(len(arms)), [LABELS.get(arm, arm) for arm in arms], fontsize=10)
        axis.invert_yaxis()
        axis.set_xlim(0, 1.12)
        axis.set_xticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
        axis.set_xlabel(f'Closed-loop task success within {args.action_budget} action steps')
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.tick_params(axis='y', length=0)
        axis.set_axisbelow(True)
        axis.grid(axis='x', alpha=.18)
    figure.suptitle('Methods compared on independently screened difficult states', fontsize=15)
    figure.text(.5, .02,
                'Bars use evaluation seeds only. Whiskers: 95% Wilson intervals within each fixed state.\n'
                'Screening and confirmation trials are excluded; these intervals do not measure generalization across states.',
                ha='center', va='bottom', fontsize=10)
    figure.tight_layout(rect=(0, .12, 1, .93), w_pad=2.5)
    for extension in ['png', 'pdf']:
        figure.savefig(args.output_dir / f'method_comparison.{extension}', dpi=180, bbox_inches='tight')
    plt.close(figure)


if __name__ == '__main__':
    main()
