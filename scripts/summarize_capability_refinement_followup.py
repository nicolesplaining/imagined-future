#!/usr/bin/env python3
"""Report a separately frozen, fresh-seed refinement follow-up."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from imagined_future.capability_difficulty import conditional_comparison, wilson_interval
from imagined_future.statistics import holm_adjust


def summarize(root):
    content = (root / 'design.json').read_bytes()
    design = json.loads(content)
    publication = json.loads((root / 'design_publication.json').read_text())
    if hashlib.sha256(content).hexdigest() != publication['design_sha256']:
        raise ValueError('follow-up design differs from its published version')
    condition, seeds, arms = design['condition'], design['seeds'], design['arms']
    if len(seeds) != len(set(seeds)) or len(arms) != len(set(arms)):
        raise ValueError('duplicate planned seeds or arms')
    if design['planned_trials'] != len(seeds) * len(arms):
        raise ValueError('planned trial count differs from the design')
    rows = [json.loads(p.read_text()) for p in sorted((root / 'run').glob('*/summary.json'))
            if '.interrupted_' not in p.parent.name]
    identities = set()
    for row in rows:
        key = (row['seed'], row['arm'])
        if (row['task_id'] != condition['task_id']
                or row['initial_state_index'] != condition['initial_state_index']
                or row['seed'] not in seeds or row['arm'] not in arms or key in identities):
            raise ValueError('duplicate or unplanned follow-up outcome')
        if row['status'] == 'complete' and type(row.get('success')) is not bool:
            raise ValueError('completed outcome requires Boolean success')
        identities.add(key)
    group = {'condition': condition, 'seeds': seeds, 'planned_trials': design['planned_trials'],
             'statuses': dict(Counter(row['status'] for row in rows)), 'arms': {}}
    for arm in arms:
        observed = [r for r in rows if r['arm'] == arm]
        complete = [r for r in observed if r['status'] == 'complete']
        n, successes = len(complete), sum(r['success'] for r in complete)
        group['arms'][arm] = {
            'planned': len(seeds), 'completed': n, 'successes': successes,
            'errors': sum(r['status'] == 'error' for r in observed),
            'unrecorded': len(seeds) - len(observed), 'success_rate': successes / n if n else None,
            'conditional_wilson_95ci': wilson_interval(successes, n) if n == len(seeds) else None,
            'mean_restricted_completion_steps': sum(r['policy_steps'] if r['success'] else design['max_policy_steps'] for r in complete) / n if n else None,
            'mean_inference_calls': sum(r['inference_calls'] for r in complete) / n if n else None,
        }
    comparisons = [conditional_comparison(rows, seeds, design['treatment'], control)
                   for control in design['controls']]
    for comparison in comparisons:
        test = comparison['exact_paired_test']
        if test is not None:
            # This follow-up prospectively specified a one-sided improvement test.
            n, positive = test['nonzero_units'], test['positive_units']
            test['p_value'] = sum(math.comb(n, k) for k in range(positive, n + 1)) / 2**n
            test['alternative'] = 'greater'
    adjusted = holm_adjust([c['exact_paired_test']['p_value'] if c['exact_paired_test'] else 1.
                            for c in comparisons])
    for comparison, p in zip(comparisons, adjusted):
        comparison['holm_p_value'] = p if comparison['exact_paired_test'] else None
        comparison['multiplicity_family_size'] = len(comparisons)
    group['primary_comparisons'] = comparisons
    count = group['statuses'].get('complete', 0)
    return {
        'scope': design['scope'], 'status': 'complete' if count == design['planned_trials'] else 'incomplete',
        'planned_evaluation_trials': design['planned_trials'], 'completed_evaluation_trials': count,
        'conditions': [group], 'design_sha256': publication['design_sha256'],
        'design_public_commit': publication['commit'],
        'reporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations': [
            'This follow-up was selected after viewing the main drawer results; it is exploratory.',
            'All follow-up seeds are new and its results are analyzed separately from the main study.',
            'Inference is conditional on one fixed physical state, not generalization across states.',
            'Small samples have limited power. Incomplete pairs and administrative interruptions are unknown.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    target = args.root / 'refinement_results.json'
    temporary = target.with_suffix('.partial')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(target)
    print(json.dumps({'status': result['status'], 'completed': result['completed_evaluation_trials']}))


if __name__ == '__main__':
    main()
