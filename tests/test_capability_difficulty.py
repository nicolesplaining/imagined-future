import json
import importlib.util
from pathlib import Path

import pytest

from imagined_future.capability_difficulty import conditional_comparison, native_evidence, qualifies, validate_design
from imagined_future.capability import ARMS, freeze_json


def test_screen_requires_complete_native_outcomes_and_ignores_treatments(tmp_path):
    condition = {'task_id': 3, 'initial_state_index': 43}
    for seed, success in [(1, False), (2, True)]:
        d = tmp_path / f'task3_init43_seed{seed}_native'
        d.mkdir()
        (d / 'summary.json').write_text(json.dumps(dict(condition, seed=seed, arm='native', status='complete', success=success)))
    d = tmp_path / 'task3_init43_seed1_value5'
    d.mkdir()
    (d / 'summary.json').write_text('treatment data must remain unread')
    evidence = native_evidence(tmp_path, condition, [1, 2])
    assert qualifies(evidence, 1, 1)
    assert not qualifies(native_evidence(tmp_path, condition, [1, 2, 3]), 0, 3)
    p = tmp_path / 'task3_init43_seed1_native/summary.json'
    row = json.loads(p.read_text())
    row['status'] = 'error'
    p.write_text(json.dumps(row))
    assert not native_evidence(tmp_path, condition, [1, 2])['eligible_for_selection']


def test_design_prohibits_reusing_selection_seeds():
    design = {'screen_seeds': list(range(8)), 'confirmation_seeds': list(range(8, 12)),
              'evaluation_seeds': list(range(12, 36)), 'conditions': [{'task_id': 0, 'initial_state_index': 4}],
              'max_conditions': 2}
    validate_design(design)
    design['evaluation_seeds'][0] = 0
    with pytest.raises(ValueError, match='disjoint'):
        validate_design(design)


def test_conditional_test_preserves_failures_and_requires_every_planned_pair():
    rows = [dict(task_id=3, initial_state_index=43, seed=s, arm=a, status='complete', success=a=='transfer')
            for s in range(6) for a in ['transfer', 'native']]
    result = conditional_comparison(rows, list(range(6)), 'transfer', 'native')
    assert result['success_difference'] == 1
    assert result['exact_paired_test']['p_value'] == .03125
    incomplete = conditional_comparison(rows[:-1], list(range(6)), 'transfer', 'native')
    assert incomplete['success_difference'] is None
    assert incomplete['exact_paired_test'] is None
    with pytest.raises(ValueError, match='duplicate'):
        conditional_comparison(rows + rows[:1], list(range(6)), 'transfer', 'native')
    rows[0]['initial_state_index'] = 42
    with pytest.raises(ValueError, match='single physical state'):
        conditional_comparison(rows, list(range(6)), 'transfer', 'native')


def test_report_excludes_screening_successes_and_preserves_unknown_outcomes(tmp_path):
    spec = importlib.util.spec_from_file_location('difficulty_report', Path(__file__).resolve().parents[1] / 'scripts/summarize_capability_difficulty.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    condition = {'task_id': 3, 'initial_state_index': 43}
    freeze_json(tmp_path / 'campaign_protocol.json', {'design': {'max_policy_steps': 520, 'primary_controls': ['native']}})
    digest = freeze_json(tmp_path / 'selection.json', {'selected_conditions': [condition], 'screen_successes': 8})
    freeze_json(tmp_path / 'evaluation_plan.json', {'selection_sha256': digest, 'planned_trials': 4,
                'arms': ['native', 'value4_wrist'], 'jobs': [{'condition': condition, 'seeds': [1, 2], 'output': 'evaluation/shard0'}]})
    for seed in [1, 2]:
        for arm in ['native', 'value4_wrist']:
            row = dict(condition, seed=seed, arm=arm, status='complete', success=arm!='native', policy_steps=100, inference_calls=8)
            freeze_json(tmp_path / f'evaluation/shard0/task3_init43_seed{seed}_{arm}/summary.json', row)
    report = module.summarize(tmp_path)
    assert report['status'] == 'complete'
    assert report['conditions'][0]['arms']['native']['successes'] == 0
    assert report['conditions'][0]['primary_comparisons'][0]['success_difference'] == 1
    p = tmp_path / 'evaluation/shard0/task3_init43_seed2_native/summary.json'
    row = json.loads(p.read_text())
    row.update(status='error', success=None)
    p.write_text(json.dumps(row))
    report = module.summarize(tmp_path)
    native = report['conditions'][0]['arms']['native']
    assert native['completed'] == 1 and native['errors'] == 1
    assert report['conditions'][0]['primary_comparisons'][0]['exact_paired_test'] is None


def test_random_control_matches_five_candidate_budget():
    assert ARMS['random5'].candidates == ARMS['value5'].candidates == 5
    assert ARMS['random5'].scorer == 'random' and ARMS['random5'].transfer == 'none'
