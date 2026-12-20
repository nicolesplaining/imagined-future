#!/usr/bin/env python3
"""Report frozen, paired drawer-goal comparisons without treating missing runs as failures."""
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
    stop_path = root / 'early_stop.json'
    early_stop = json.loads(stop_path.read_text()) if stop_path.exists() else None
    rows = []
    for path in sorted((root / 'evaluation').glob('shard*/*/summary.json')):
        if '.interrupted_' in path.parent.name:
            continue
        row = json.loads(path.read_text())
        if (row['task_id'] != 3 or row['initial_state_index'] != design['initial_state_index']
                or row['seed'] not in design['seeds'] or row['arm'] not in design['arms']):
            raise ValueError('unplanned evaluation episode')
        rows.append(row)
    ids = [(r['seed'], r['arm']) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate episode')
    arms = {}
    for arm in design['arms']:
        observed = [r for r in rows if r['arm'] == arm]
        complete = [r for r in observed if r['status'] == 'complete']
        if any(type(r.get('success')) is not bool for r in complete):
            raise ValueError('invalid completed outcome')
        n = len(complete); successes = sum(r['success'] for r in complete)
        goals = Counter()
        for r in complete:
            labels = {p['predicate']: p['value'] for p in r['final_predicates']['predicates']}
            goals[f"inside_{int(labels['in'])}_closed_{int(labels['close'])}"] += 1
        arms[arm] = {'planned': len(design['seeds']), 'completed': n, 'successes': successes,
                     'success_rate': successes/n if n else None,
                     'conditional_wilson_95ci': wilson_interval(successes,n) if n == len(design['seeds']) and early_stop is None else None,
                     'statuses': dict(Counter(r['status'] for r in observed)), 'terminal_goals': dict(goals),
                     'mean_inference_calls': sum(r['inference_calls'] for r in complete)/n if n else None,
                     'mean_restricted_completion_steps': sum(r['policy_steps'] if r['success'] else design['max_policy_steps'] for r in complete)/n if n else None}
    primary = [conditional_comparison(rows, design['seeds'], 'drawer4_all', control)
               for control in design['primary_controls']]
    adjusted = holm_adjust([r['exact_paired_test']['p_value'] if r['exact_paired_test'] else 1. for r in primary])
    for row, p in zip(primary, adjusted):
        row['holm_p_value'] = p if row['exact_paired_test'] else None
        row['multiplicity_family_size'] = len(primary)
    secondary = [conditional_comparison(rows, design['seeds'], a, b)
                 for a,b in design['secondary_comparisons']]
    if early_stop is not None:
        for comparison in primary + secondary:
            comparison['exact_paired_test'] = None
            if 'holm_p_value' in comparison:
                comparison['holm_p_value'] = None
            comparison['inference_withheld_reason'] = 'Outcome-informed early stop; descriptive results only.'
    completed_by_seed = {}
    for row in rows:
        if row['status'] == 'complete':
            completed_by_seed.setdefault(row['seed'], {})[row['arm']] = row
    common_seeds = [seed for seed in design['seeds']
                    if set(completed_by_seed.get(seed, {})) == set(design['arms'])]
    matched = {'scope': 'Descriptive common-seed cohort; no sequential or confirmatory inference.',
               'seeds': common_seeds,
               'arms': {arm: {'completed': len(common_seeds),
                              'successes': sum(completed_by_seed[s][arm]['success'] for s in common_seeds)}
                        for arm in design['arms']}}
    completed = sum(r['status'] == 'complete' for r in rows)
    planned = len(design['arms']) * len(design['seeds'])
    return {'scope': 'Explicit visual bowl-containment and drawer-closure ranking; fresh seeds at one selected physical state.',
            'status': 'stopped_early' if early_stop is not None else 'complete' if completed == planned else 'incomplete' if (root/'campaign_finished.json').exists() else 'running',
            'planned_trials': planned, 'completed_trials': completed, 'arms': arms,
            'early_stop': early_stop, 'matched_complete_cohort': matched,
            'reporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'primary_comparisons': primary, 'secondary_comparisons': secondary,
            'limitations': ['Conditional on one previously selected task/state, not a task population estimate.',
                           'Closure uses an RGB probe trained on historical simulator labels; containment and placement use a frozen language-vision judge. No online simulator state or candidate execution enters ranking.',
                           'Predicted images can be optimistic or outside the scorer training distribution.',
                           'Candidate pools are shared at matched states; later closed-loop states diverge.',
                           'Future insertion enforces selected content repeatedly during denoising.',
                           'Missing and interrupted runs are unknown outcomes, never counted as task failures.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('root',type=Path);args=parser.parse_args()
    report=summarize(args.root);path=args.root/'drawer_goal_results.json';temporary=path.with_suffix('.partial')
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');temporary.replace(path)
    print(json.dumps({'status':report['status'],'completed_trials':report['completed_trials'],
                      'arms':{k:[v['successes'],v['completed']] for k,v in report['arms'].items()}}))


if __name__ == '__main__':
    main()
