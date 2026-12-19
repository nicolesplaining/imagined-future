"""Native-only difficulty calibration followed by independent seed comparisons."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from imagined_future.statistics import exact_sign_test


def native_evidence(root: Path, condition: dict, seeds: list[int]) -> dict:
    """Read exactly the prescribed native trials; never inspect treatment results."""
    task, state = condition['task_id'], condition['initial_state_index']
    evidence, successes = [], 0
    for seed in seeds:
        relative = f'task{task}_init{state}_seed{seed}_native/summary.json'
        path = root / relative
        if not path.exists():
            return {'eligible_for_selection': False, 'reason': 'missing prescribed native trial',
                    'missing': relative, 'evidence': evidence}
        content = path.read_bytes()
        row = json.loads(content)
        if tuple(row.get(k) for k in ['task_id', 'initial_state_index', 'seed', 'arm']) != (task, state, seed, 'native'):
            raise ValueError('native record identity differs from prescribed condition')
        evidence.append({'path': relative, 'sha256': hashlib.sha256(content).hexdigest(), 'summary': row})
        if row.get('status') != 'complete' or type(row.get('success')) is not bool:
            return {'eligible_for_selection': False, 'reason': 'native outcome unavailable', 'evidence': evidence}
        successes += row['success']
    return {'eligible_for_selection': True, 'successes': successes, 'trials': len(seeds),
            'success_rate': successes / len(seeds), 'evidence': evidence}


def qualifies(evidence: dict, minimum: int, maximum: int) -> bool:
    return evidence.get('eligible_for_selection') is True and minimum <= evidence['successes'] <= maximum


def validate_design(design: dict) -> None:
    groups = [design[k] for k in ['screen_seeds', 'confirmation_seeds', 'evaluation_seeds']]
    flat = [s for group in groups for s in group]
    if any(not group for group in groups) or len(flat) != len(set(flat)):
        raise ValueError('screening, confirmation, and evaluation seeds must be nonempty and disjoint')
    conditions = [(c['task_id'], c['initial_state_index']) for c in design['conditions']]
    if not conditions or len(conditions) != len(set(conditions)):
        raise ValueError('conditions must be nonempty and unique')
    if len(groups[0]) != 8 or len(groups[1]) != 4 or len(groups[2]) != 24:
        raise ValueError('design requires 8 screening, 4 confirmation, and 24 evaluation seeds')
    if design['max_conditions'] != 2:
        raise ValueError('design supports at most two selected conditions')


def wilson_interval(successes: int, trials: int) -> list[float] | None:
    if not trials:
        return None
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def conditional_comparison(rows: list[dict], seeds: list[int], treatment: str, control: str) -> dict:
    """Inference over fresh random seeds for one fixed physical state only."""
    table = {}
    states = set()
    for row in rows:
        if row['arm'] not in [treatment, control]:
            continue
        states.add((row['task_id'], row['initial_state_index']))
        key = (row['seed'], row['arm'])
        if key in table or row['seed'] not in seeds:
            raise ValueError('duplicate or unplanned comparison trial')
        table[key] = row
    if len(states) > 1:
        raise ValueError('conditional comparison requires a single physical state')
    differences, missing = [], []
    for seed in seeds:
        pair = [table.get((seed, arm)) for arm in [treatment, control]]
        if any(r is None or r.get('status') != 'complete' or type(r.get('success')) is not bool for r in pair):
            missing.append(seed)
            continue
        differences.append(int(pair[0]['success']) - int(pair[1]['success']))
    complete = not missing
    return {'treatment': treatment, 'control': control, 'planned_pairs': len(seeds),
            'completed_pairs': len(differences), 'missing_or_error_seeds': missing,
            'all_planned_pairs_complete': complete,
            'success_difference': sum(differences) / len(differences) if complete else None,
            'treatment_only_successes': differences.count(1), 'control_only_successes': differences.count(-1),
            'exact_paired_test': exact_sign_test(differences) if complete else None,
            'scope': 'Conditional on this selected physical state; seeds are independent Monte Carlo replicates, not independent tasks or states.'}
