import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location('campaign_summary', Path(__file__).parents[1] / 'scripts/summarize_capability_campaign.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_complete_state_summary_requires_all_seeds_and_keeps_errors_separate():
    protocol = {'task_ids': [0, 1], 'initial_states': [2], 'seeds': [3, 4], 'arms': ['a', 'b']}
    rows = [dict(task_id=task, initial_state_index=2, seed=seed, arm=arm, status='complete')
            for task in [0, 1] for seed in [3, 4] for arm in ['a', 'b']]
    rows[-1]['status'] = 'error'
    matched, coverage, planned = MODULE.fully_observed_states(rows, protocol)
    assert planned == 8 and len(matched) == 4
    assert {row['task_id'] for row in matched} == {0}
    assert coverage['task1_init2'] == {'planned': 4, 'observed': 4, 'complete': 3, 'fully_observed': False}
    matched, coverage, _ = MODULE.fully_observed_states(rows[:-1], protocol)
    assert len(matched) == 4 and coverage['task1_init2']['observed'] == 3


def test_unplanned_and_duplicate_trials_cannot_inflate_coverage():
    protocol = {'task_ids': [0], 'initial_states': [2], 'seeds': [3], 'arms': ['a']}
    row = dict(task_id=0, initial_state_index=2, seed=3, arm='a', status='complete')
    with pytest.raises(ValueError, match='duplicate trial'):
        MODULE.fully_observed_states([row, row], protocol)
    with pytest.raises(ValueError, match='unexpected'):
        MODULE.fully_observed_states([{**row, 'seed': 99}], protocol)
