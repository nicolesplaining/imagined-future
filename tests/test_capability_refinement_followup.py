import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def reporter():
    path = Path(__file__).resolve().parents[1] / 'scripts/summarize_capability_refinement_followup.py'
    spec = importlib.util.spec_from_file_location('refinement_followup_report', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.summarize


def fixture(root):
    arms = ['native', 'random2', 'value2', 'self_refine2']
    design = {'scope': 'Synthetic test', 'condition': {'task_id': 3, 'initial_state_index': 43},
              'seeds': list(range(8)), 'arms': arms, 'treatment': 'self_refine2',
              'controls': arms[:3], 'planned_trials': 32, 'max_policy_steps': 520}
    data = json.dumps(design).encode()
    (root / 'design.json').write_bytes(data)
    (root / 'design_publication.json').write_text(json.dumps({
        'commit': 'fixture', 'design_sha256': hashlib.sha256(data).hexdigest()}))
    for seed in design['seeds']:
        for arm in arms:
            folder = root / 'run' / f'{seed}_{arm}'
            folder.mkdir(parents=True)
            row = dict(design['condition'], seed=seed, arm=arm, status='complete',
                       success=arm == 'self_refine2', policy_steps=100, inference_calls=14)
            (folder / 'summary.json').write_text(json.dumps(row))


def test_separate_seed_report_and_prespecified_one_sided_test(tmp_path):
    fixture(tmp_path)
    (tmp_path / 'main_evaluation').mkdir()
    (tmp_path / 'main_evaluation/summary.json').write_text('must not be read')
    report = reporter()(tmp_path)
    assert report['completed_evaluation_trials'] == 32
    assert report['conditions'][0]['arms']['native']['successes'] == 0
    comparisons = report['conditions'][0]['primary_comparisons']
    assert all(c['exact_paired_test']['p_value'] == 1 / 256 for c in comparisons)
    assert all(c['holm_p_value'] == 3 / 256 for c in comparisons)


def test_interrupted_outcome_never_becomes_failure_or_partial_inference(tmp_path):
    fixture(tmp_path)
    path = tmp_path / 'run/0_self_refine2/summary.json'
    row = json.loads(path.read_text())
    row.update(status='interrupted', success=None)
    path.write_text(json.dumps(row))
    report = reporter()(tmp_path)
    assert report['status'] == 'incomplete'
    assert report['conditions'][0]['arms']['self_refine2']['completed'] == 7
    assert report['conditions'][0]['arms']['self_refine2']['conditional_wilson_95ci'] is None
    assert all(c['exact_paired_test'] is None for c in report['conditions'][0]['primary_comparisons'])


def test_losses_cannot_be_reported_as_evidence_of_improvement(tmp_path):
    fixture(tmp_path)
    for path in (tmp_path / 'run').glob('*/summary.json'):
        row = json.loads(path.read_text())
        row['success'] = not row['success']
        path.write_text(json.dumps(row))
    comparisons = reporter()(tmp_path)['conditions'][0]['primary_comparisons']
    assert all(c['success_difference'] == -1 for c in comparisons)
    assert all(c['exact_paired_test']['p_value'] == 1 for c in comparisons)


def test_rejects_mutated_design_and_wrong_physical_state(tmp_path):
    fixture(tmp_path)
    path = tmp_path / 'run/0_native/summary.json'
    row = json.loads(path.read_text())
    row['initial_state_index'] = 42
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='unplanned'):
        reporter()(tmp_path)
    (tmp_path / 'design.json').write_text('{}')
    with pytest.raises(ValueError, match='published version'):
        reporter()(tmp_path)
