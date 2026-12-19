#!/usr/bin/env python3
"""Report primary success and exploratory completion-cost pathway interactions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from imagined_future.capability import paired_success_difference, paired_success_interaction
from imagined_future.completion_metrics import (
    completed_table, paired_completion_efficiency, paired_completion_interaction,
)
from imagined_future.statistics import cluster_bootstrap_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    run = args.root / 'rollouts'
    protocol = json.loads((run / 'protocol.json').read_text())
    rows = [json.loads(path.read_text()) for path in sorted(run.glob('*/summary.json'))
            if '.interrupted_' not in path.parent.name]
    matched = completed_table(rows, protocol['arms'])
    common = [row for entries in matched.values() for row in entries.values()]
    budget = protocol['max_policy_steps']
    gains, success_interactions, completion_interactions = {}, {}, {}
    for scope in ['unblocked', 'future', 'current']:
        suffix = '' if scope == 'unblocked' else f'_{scope}_block'
        selected, random = 'value4_wrist' + suffix, 'random4_wrist' + suffix
        gains[scope] = {
            'success': paired_success_difference(common, selected, random),
            'completion': paired_completion_efficiency(common, selected, random, budget=budget),
        }
        if scope != 'unblocked':
            arms = dict(selected='value4_wrist', random='random4_wrist',
                        blocked_selected=selected, blocked_random=random)
            success_interactions[scope] = paired_success_interaction(common, **arms)
            completion_interactions[scope] = paired_completion_interaction(common, budget=budget, **arms)
    primary_cost_comparisons = []
    replication = args.root / 'replication_protocol.json'
    if replication.exists():
        for treatment, control in json.loads(replication.read_text())['primary_cost_comparisons']:
            primary_cost_comparisons.append({
                'completion': paired_completion_efficiency(common, treatment, control, budget=budget),
                'success': paired_success_difference(common, treatment, control),
            })
    current_effects = completion_interactions['current']['state_effects']
    future_effects = completion_interactions['future']['state_effects']
    specificity = {key: current_effects[key] - future_effects[key] for key in current_effects}
    specificity_summary = cluster_bootstrap_mean(specificity, seed=1901) if len(specificity) > 1 else {
        'units': len(specificity), 'mean': next(iter(specificity.values()), None), 'lower': None, 'upper': None,
    }
    report = {
        'scope': ('Prospectively specified fresh-task replication; physical-step cost and success reported separately.' if replication.exists() else
                  'Primary success interactions plus post-hoc exploratory secondary physical-step costs.') + ' No multiplicity-adjusted claims. Completion efficiency does not establish task-success mediation.',
        'pairing': 'Require every prespecified arm at a state/seed, then average paired seeds within physical state.',
        'statuses': dict(Counter(row['status'] for row in rows)),
        'prespecified_episodes': len(protocol['task_ids']) * len(protocol['initial_states']) * len(protocol['seeds']) * len(protocol['arms']),
        'matched_state_seed_units': len(matched),
        'observed_success_ceiling': bool(common) and all(row['success'] for row in common),
        'ceiling_note': 'If all observed trials succeed, zero success contrasts and degenerate empirical bootstrap intervals do not establish equivalence or absence of pathway influence.',
        'selection_gains': gains, 'primary_success_interactions': success_interactions,
        'secondary_completion_interactions': completion_interactions,
        'prespecified_replication_comparisons': primary_cost_comparisons,
        'future_vs_current_selection_gain': {'scope': 'Positive means the selected-versus-random physical-step saving is larger under future blocking than under current-state blocking.',
                                            'state_effects': specificity, 'descriptive_bootstrap': specificity_summary},
    }
    output = args.root / 'secondary_analysis.json'
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    print(json.dumps({key: report[key] for key in ['matched_state_seed_units', 'observed_success_ceiling',
                                                   'secondary_completion_interactions']}))


if __name__ == '__main__':
    main()
