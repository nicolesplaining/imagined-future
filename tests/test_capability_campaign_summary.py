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


def test_seed_prefix_keeps_task_failures_and_requires_every_state_and_arm():
    protocol = {'task_ids': [0, 1], 'initial_states': [2], 'seeds': [3, 4, 5], 'arms': ['a', 'b']}
    rows = [dict(task_id=task, initial_state_index=2, seed=seed, arm=arm,
                 status='complete', success=False)
            for seed in [3, 4, 5] for task in [0, 1] for arm in ['a', 'b']]
    # The middle block is incomplete. A complete later block must not be cherry-picked.
    missing = [r for r in rows if not (r['seed'] == 4 and r['task_id'] == 1 and r['arm'] == 'b')]
    retained, seeds = MODULE.completed_seed_prefix(missing, protocol)
    assert seeds == [3] and len(retained) == 4
    assert all(r['success'] is False for r in retained)
    primary, coverage, _ = MODULE.fully_observed_states(missing, protocol)
    assert {row['task_id'] for row in primary} == {0}
    assert coverage['task1_init2']['fully_observed'] is False


def test_error_in_first_block_cannot_be_skipped_for_later_complete_blocks():
    protocol = {'task_ids': [0], 'initial_states': [2], 'seeds': [3, 4], 'arms': ['a']}
    rows = [dict(task_id=0, initial_state_index=2, seed=seed, arm='a', status=status)
            for seed, status in [(3, 'error'), (4, 'complete')]]
    assert MODULE.completed_seed_prefix(rows, protocol) == ([], [])


def test_budget_interruptions_are_not_network_errors_or_task_failures():
    rows = [
        dict(status='error', error_type='TimeoutError', error='campaign deadline reached mid-episode'),
        dict(status='error', error_type='TimeoutError', error='network request timeout'),
        dict(status='error', error_type='RuntimeError', error='model failure'),
        dict(status='complete', success=False),
    ]
    result = MODULE.classify_errors(rows)
    assert result['administrative_budget_interruptions'] == 1
    assert result['other_runtime_errors'] == 2
