"""Outcome-blind-to-treatment enrollment of native-failure states."""
from __future__ import annotations

import hashlib
from itertools import product
import json
from pathlib import Path


def enroll_native_failures(root: Path, *, fresh_seeds: list[int]) -> dict:
    """Require every prescribed native trial, and never read treatment outcomes."""
    protocol_path = root / 'protocol.json'
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    if 'native' not in protocol['arms']:
        raise ValueError('source protocol has no native control')
    for key in ('task_ids', 'initial_states', 'seeds'):
        if not protocol[key] or len(set(protocol[key])) != len(protocol[key]):
            raise ValueError(f'empty or duplicate source {key}')
    if set(fresh_seeds) & set(protocol['seeds']):
        raise ValueError('follow-up seeds overlap source seeds')
    if len(set(fresh_seeds)) != len(fresh_seeds) or not fresh_seeds:
        raise ValueError('empty or duplicate follow-up seeds')
    evidence, enrolled = [], []
    for task, state in product(protocol['task_ids'], protocol['initial_states']):
        failures = 0
        for seed in protocol['seeds']:
            relative = f'task{task}_init{state}_seed{seed}_native/summary.json'
            content = (root / relative).read_bytes()
            row = json.loads(content)
            expected = (task, state, seed, 'native')
            actual = tuple(row.get(k) for k in ('task_id', 'initial_state_index', 'seed', 'arm'))
            if actual != expected or row.get('status') != 'complete' or type(row.get('success')) is not bool:
                raise ValueError(f'not a valid completed native trial: {relative}')
            failures += not row['success']
            evidence.append({'path': relative, 'sha256': hashlib.sha256(content).hexdigest(),
                             'summary': row})
        if failures:
            enrolled.append({'task_id': task, 'initial_state_index': state,
                             'native_failures': failures, 'native_trials': len(protocol['seeds'])})
    return {'source_protocol': protocol, 'source_protocol_sha256': hashlib.sha256(protocol_bytes).hexdigest(),
            'native_evidence': evidence, 'enrolled_states': enrolled,
            'selection_scope': 'Every source state with at least one native failure; treatment outcomes unread.'}


def cohort_time_budget(*, now: float, deadline: float, trials: int, remaining_trials: int) -> float:
    if trials < 0 or remaining_trials < trials:
        raise ValueError('invalid trial allocation')
    return max(0., deadline - now) * trials / remaining_trials if remaining_trials else 0.
