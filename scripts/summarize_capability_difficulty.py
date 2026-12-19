#!/usr/bin/env python3
"""Report each difficulty-selected condition without pooling screening outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from imagined_future.capability_difficulty import conditional_comparison, wilson_interval
from imagined_future.statistics import holm_adjust


def summarize(root):
    protocol = json.loads((root / 'campaign_protocol.json').read_text())
    design = protocol['design']
    selection_path = root / 'selection.json'
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else None
    plan_path = root / 'evaluation_plan.json'
    result = {'scope': 'Fresh-seed method comparisons conditional on native-difficulty-selected physical states.',
              'selection': selection, 'conditions': [], 'status': 'calibration_in_progress',
              'limitations': ['Screening and confirmation outcomes are excluded from treatment comparisons.',
                             'Intervals describe random-seed uncertainty within fixed states, not generalization to other states or tasks.',
                             'Selection does not guarantee low native success on fresh evaluation seeds.',
                             'Missing outcomes and administrative interruptions are unknown, never task failures.',
                             'Small conditional samples have limited power for modest gains.'],
              'reporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not plan_path.exists():
        if selection is not None:
            result['status'] = 'no_qualifying_condition' if not selection['selected_conditions'] else 'evaluation_pending'
        return result
    plan = json.loads(plan_path.read_text())
    if hashlib.sha256(selection_path.read_bytes()).hexdigest() != plan['selection_sha256']:
        raise ValueError('evaluation plan does not match frozen selection')
    grouped = {}
    for job in plan['jobs']:
        condition = job['condition']
        key = (condition['task_id'], condition['initial_state_index'])
        group = grouped.setdefault(key, {'condition': condition, 'seeds': [], 'rows': []})
        group['seeds'].extend(job['seeds'])
        for path in sorted((root / job['output']).glob('*/summary.json')):
            if '.interrupted_' in path.parent.name:
                continue
            row = json.loads(path.read_text())
            if ((row['task_id'], row['initial_state_index']) != key
                    or row['seed'] not in job['seeds'] or row['arm'] not in plan['arms']):
                raise ValueError('unplanned evaluation record')
            group['rows'].append(row)
    primary = []
    for group in grouped.values():
        rows, seeds = group.pop('rows'), group['seeds']
        if len(seeds) != len(set(seeds)):
            raise ValueError('evaluation seeds overlap across shards')
        identities = [(row['seed'], row['arm']) for row in rows]
        if len(identities) != len(set(identities)):
            raise ValueError('duplicate evaluation record')
        group['planned_trials'] = len(seeds) * len(plan['arms'])
        group['terminal_trials'] = len(rows)
        group['statuses'] = dict(Counter(row['status'] for row in rows))
        group['arms'] = {}
        for arm in plan['arms']:
            observed = [row for row in rows if row['arm'] == arm]
            complete = [row for row in observed if row['status'] == 'complete']
            if any(type(row.get('success')) is not bool for row in complete):
                raise ValueError('completed trial requires a Boolean success outcome')
            n, successes = len(complete), sum(row['success'] for row in complete)
            group['arms'][arm] = {
                'planned': len(seeds), 'completed': n, 'successes': successes,
                'errors': sum(row['status'] == 'error' for row in observed),
                'unrecorded': len(seeds) - len(observed), 'success_rate': successes / n if n else None,
                'conditional_wilson_95ci': wilson_interval(successes, n) if n == len(seeds) else None,
                'mean_restricted_completion_steps': sum(row['policy_steps'] if row['success'] else design['max_policy_steps'] for row in complete) / n if n else None,
                'mean_inference_calls': sum(row['inference_calls'] for row in complete) / n if n else None,
            }
        group['primary_comparisons'] = []
        for control in design['primary_controls']:
            comparison = conditional_comparison(rows, seeds, 'value4_wrist', control)
            group['primary_comparisons'].append(comparison)
            primary.append(comparison)
        group['secondary_comparisons'] = [conditional_comparison(rows, seeds, arm, 'native')
                                          for arm in plan['arms'] if arm not in ['native', 'value4_wrist']]
        group['errors'] = [row for row in rows if row['status'] == 'error']
        result['conditions'].append(group)
    adjusted = holm_adjust([c['exact_paired_test']['p_value'] if c['exact_paired_test'] else 1. for c in primary])
    for comparison, p in zip(primary, adjusted):
        comparison['holm_p_value'] = p if comparison['exact_paired_test'] else None
        comparison['multiplicity_family_size'] = len(primary)
    result['planned_evaluation_trials'] = plan['planned_trials']
    result['completed_evaluation_trials'] = sum(c['statuses'].get('complete', 0) for c in result['conditions'])
    terminal = root / 'campaign_finished.json'
    result['controller_result'] = json.loads(terminal.read_text()) if terminal.exists() else None
    result['status'] = ('complete' if result['completed_evaluation_trials'] == plan['planned_trials'] else
                        'incomplete' if terminal.exists() else 'evaluation_in_progress')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    path = args.root / 'difficulty_results.json'
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    print(json.dumps({'status': report['status'], 'conditions': len(report['conditions']),
                      'completed_evaluation_trials': report.get('completed_evaluation_trials', 0)}))


if __name__ == '__main__':
    main()
