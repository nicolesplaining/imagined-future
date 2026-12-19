import json
from pathlib import Path

import pytest

from imagined_future.capability_recovery import cohort_time_budget, enroll_native_failures


def source(tmp_path):
    (tmp_path / 'protocol.json').write_text(json.dumps({
        'arms': ['native', 'value2'], 'task_ids': [0, 1], 'initial_states': [43], 'seeds': [7, 9]}))
    for task in [0, 1]:
        for seed in [7, 9]:
            folder = tmp_path / f'task{task}_init43_seed{seed}_native'
            folder.mkdir()
            (folder / 'summary.json').write_text(json.dumps({
                'task_id': task, 'initial_state_index': 43, 'seed': seed, 'arm': 'native',
                'status': 'complete', 'success': task == 0 or seed == 9}))
    return tmp_path


def test_enrollment_ignores_all_treatment_results(tmp_path):
    root = source(tmp_path)
    treatment = root / 'task0_init43_seed7_value2'
    treatment.mkdir()
    (treatment / 'summary.json').write_text('broken treatment data must not influence enrollment')
    result = enroll_native_failures(root, fresh_seeds=[11, 13])
    assert result['enrolled_states'] == [{'task_id': 1, 'initial_state_index': 43,
                                          'native_failures': 1, 'native_trials': 2}]
    assert len(result['native_evidence']) == 4
    assert all(len(row['sha256']) == 64 for row in result['native_evidence'])


@pytest.mark.parametrize('change', ['missing', 'error', 'integer_success', 'wrong_seed'])
def test_incomplete_or_invalid_native_prevents_enrollment(tmp_path, change):
    root = source(tmp_path)
    path = root / 'task1_init43_seed7_native/summary.json'
    if change == 'missing':
        path.unlink()
    else:
        row = json.loads(path.read_text())
        row.update({'error': {'status': 'error'}, 'integer_success': {'success': 0},
                    'wrong_seed': {'seed': 999}}[change])
        path.write_text(json.dumps(row))
    with pytest.raises((ValueError, FileNotFoundError)):
        enroll_native_failures(root, fresh_seeds=[11, 13])


def test_fresh_seeds_and_empty_enrollment(tmp_path):
    root = source(tmp_path)
    with pytest.raises(ValueError, match='overlap'):
        enroll_native_failures(root, fresh_seeds=[7, 11])
    for path in root.glob('*/summary.json'):
        row = json.loads(path.read_text())
        row['success'] = True
        path.write_text(json.dumps(row))
    assert enroll_native_failures(root, fresh_seeds=[11, 13])['enrolled_states'] == []


def test_proportional_budget_respects_deadline_and_early_completion():
    assert cohort_time_budget(now=100, deadline=1100, trials=40, remaining_trials=80) == 500
    assert cohort_time_budget(now=300, deadline=1100, trials=40, remaining_trials=40) == 800
    assert cohort_time_budget(now=1200, deadline=1100, trials=40, remaining_trials=40) == 0
    assert cohort_time_budget(now=100, deadline=1100, trials=0, remaining_trials=0) == 0
