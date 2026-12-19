#!/usr/bin/env python3
"""Summarize prospective Cosmos 3 choices using fully paired continuation seeds."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from imagined_future.statistics import cluster_bootstrap_mean


def summarize(root):
    states, errors, excluded_smoke = {}, [], []
    for failure in sorted(root.glob('*/setup_failure.json')):
        errors.append({'state': failure.parent.name, **json.loads(failure.read_text())})
    for protocol_path in sorted(root.glob('*/protocol.json')):
        folder = protocol_path.parent
        protocol = json.loads(protocol_path.read_text())
        if protocol.get('smoke'):
            excluded_smoke.append(folder.name)
            continue
        rows = [json.loads(path.read_text()) for path in folder.glob('task*/summary.json')]
        errors.extend({'state': folder.name, **row} for row in rows if row['status'] == 'error')
        complete = {(row['arm'], row['seed']): row for row in rows if row['status'] == 'complete'}
        state = {'task': protocol['task'], 'environment_seed': protocol['environment_seed'],
                 'coverage': dict(Counter(row['status'] for row in rows)), 'metrics': {}, 'comparisons': {}}
        states[folder.name] = state
        if not (folder / 'selection.json').exists():
            state['ranking_complete'] = False
            continue
        selection = json.loads((folder / 'selection.json').read_text())
        state['choices'] = selection['choices']
        seeds = protocol['continuation_seeds']
        count = len(protocol['candidate_seeds'])
        arms = {'random_candidate': [f'candidate_{i}' for i in range(count)],
                'native': ['native'], 'self_clamp': ['self_clamp'], 'random_transfer': ['random_transfer']}
        for name in ['progress', 'feasible', 'action_medoid']:
            arms[name + '_direct'] = [f"candidate_{selection['choices'][name]}"]
        arms.update({name + '_transfer': [name + '_transfer'] for name in ['progress', 'feasible']})
        for label, names in arms.items():
            expected = [(name, seed) for name in names for seed in seeds]
            if not all(key in complete for key in expected):
                continue
            selected = [complete[key] for key in expected]
            state['metrics'][label] = {'success': float(np.mean([r['success'] for r in selected])),
                'restricted_completion_steps': float(np.mean([
                    r['policy_steps'] if r['success'] else protocol['max_steps'] for r in selected])),
                'episodes': len(selected), 'continuation_seeds': seeds}
        comparisons = [('self_clamp', 'native')]
        for name in ['progress', 'feasible']:
            comparisons.extend([(name + '_direct', 'random_candidate'), (name + '_direct', 'action_medoid_direct'),
                                (name + '_transfer', 'random_transfer'), (name + '_transfer', name + '_direct'),
                                (name + '_transfer', 'native')])
        for treatment, control in comparisons:
            if treatment not in state['metrics'] or control not in state['metrics']:
                continue
            left, right = state['metrics'][treatment], state['metrics'][control]
            state['comparisons'][treatment + '_minus_' + control] = {
                'success_difference': left['success'] - right['success'],
                'completion_steps_saved': right['restricted_completion_steps'] - left['restricted_completion_steps']}
    aggregate = {}
    for name in sorted({key for state in states.values() for key in state['comparisons']}):
        aggregate[name] = {}
        for measure in ['success_difference', 'completion_steps_saved']:
            values = {unit: state['comparisons'][name][measure] for unit, state in states.items()
                      if name in state['comparisons']}
            aggregate[name][measure] = cluster_bootstrap_mean(values, seed=20261219)
    campaign_path = root / 'campaign_protocol.json'
    planned = json.loads(campaign_path.read_text())['tasks_in_order'] if campaign_path.exists() else None
    return {'scope': 'Prospective Cosmos 3 one-time future selection and native closed-loop continuation',
            'inference': 'Descriptive state bootstrap; all prespecified continuation seeds required for each comparison; small samples and multiple comparisons preclude confirmatory claims',
            'controls': 'Random-candidate baseline averages all candidates, not the best observed outcome. Action medoid uses actions only. Direct-selection and transfer are separate comparisons.',
            'computation': 'Future transfer requires additional generation. Shared hardware prevents isolated wall-clock comparisons.',
            'planned_tasks': planned,
            'tasks_without_protocol': [task for task in (planned or []) if task not in states],
            'states': states, 'aggregate': aggregate, 'errors': errors,
            'excluded_smoke_states': excluded_smoke}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    path = args.root / 'analysis.json'
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    print(json.dumps({'states': len(report['states']), 'errors': len(report['errors']), 'aggregate': report['aggregate']}))


if __name__ == '__main__':
    main()
