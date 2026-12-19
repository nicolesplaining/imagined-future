#!/usr/bin/env python3
"""Describe score resolution without treating repeated queries as independent units."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    states = defaultdict(list)
    for path in sorted(args.root.glob('*/summary.json')):
        episode = json.loads(path.read_text())
        if episode['status'] != 'complete':
            continue
        arm = episode['arm']
        state = (episode['task_id'], episode['initial_state_index'], arm)
        for selection_path in sorted(path.parent.glob('query_*/selection.json')):
            selection = json.loads(selection_path.read_text())
            values = np.asarray(selection['predicted_values'], dtype=float)
            scores = np.asarray(selection['scores'], dtype=float)
            if len(values) < 2:
                continue
            row = {'task_id': episode['task_id'], 'initial_state_index': episode['initial_state_index'],
                   'seed': episode['seed'], 'arm': arm, 'query': selection['query'],
                   'candidates': len(values), 'scorer': selection['active_arm']['scorer'],
                   'top_score_tie': bool(np.sum(scores == scores.max()) > 1),
                   'all_scores_tied': bool(np.ptp(scores) == 0),
                   'score_range': float(np.ptp(scores)), 'value_range': float(np.ptp(values)),
                   'all_values_tied': bool(np.ptp(values) == 0),
                   'any_value_at_one': bool(np.any(values == 1)), 'any_value_at_zero': bool(np.any(values == 0))}
            states[state].append(row)
    measures = ['top_score_tie', 'all_scores_tied', 'score_range', 'value_range', 'all_values_tied',
                'any_value_at_one', 'any_value_at_zero']
    per_state = []
    for (task, initial, arm), rows in states.items():
        per_state.append({'task_id': task, 'initial_state_index': initial, 'arm': arm, 'queries': len(rows),
                          'scorer': rows[0]['scorer'], **{key: float(np.mean([row[key] for row in rows])) for key in measures}})
    by_arm = {}
    for arm in sorted({row['arm'] for row in per_state}):
        selected = [row for row in per_state if row['arm'] == arm]
        by_arm[arm] = {'states': len(selected), 'queries': sum(row['queries'] for row in selected),
                       'scorer': selected[0]['scorer'],
                       **{key: float(np.mean([row[key] for row in selected])) for key in measures}}
    report = {'scope': 'Descriptive score-resolution audit on completed episodes; no counterfactual candidate-outcome evaluation',
              'weighting': 'Pool completed queries within each state/arm across continuation seeds, then equal-weight states per arm',
              'interpretation': 'Exact top ties invoke the prespecified random tie breaker. Random arms ignore their saved value scores. Learned values are clipped discounted-return predictions, not calibrated success probabilities.',
              'by_arm': by_arm, 'per_state': per_state}
    output = args.root / 'ranker_diagnostics.json'
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    print(json.dumps(by_arm))


if __name__ == '__main__':
    main()
