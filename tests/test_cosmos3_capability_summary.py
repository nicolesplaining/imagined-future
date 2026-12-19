import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('c3_summary', Path(__file__).parents[1] / 'scripts/summarize_cosmos3_capability.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_random_baseline_averages_all_candidates_and_requires_all_seeds(tmp_path):
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'protocol.json').write_text(json.dumps({'task': 'Task', 'environment_seed': 101,
        'candidate_seeds': [1, 2], 'continuation_seeds': [11, 12], 'max_steps': 900}))
    (state / 'selection.json').write_text(json.dumps({
        'choices': {'progress': 0, 'feasible': 1, 'action_medoid': 1},
        'scores': {'progress': [.8, .2], 'feasible_progress': [.1, .2]},
    }))
    for arm in ['candidate_0', 'candidate_1', 'progress_transfer', 'random_transfer']:
        for seed in [11, 12]:
            folder = state / f'task0_init101_seed{seed}_{arm}'
            folder.mkdir()
            (folder / 'summary.json').write_text(json.dumps({'arm': arm, 'seed': seed, 'status': 'complete',
                'success': arm in ['candidate_0', 'progress_transfer'], 'policy_steps': 100}))
    result = MODULE.summarize(tmp_path)['states']['state']
    assert result['metrics']['random_candidate']['success'] == .5
    assert result['comparisons']['progress_direct_minus_random_candidate']['success_difference'] == .5
    assert result['comparisons']['progress_transfer_minus_progress_direct']['success_difference'] == 0
    assert result['ranking_diagnostics']['scores']['progress']['pairwise_concordance'] == 1
    assert result['ranking_diagnostics']['scores']['feasible']['completion_pairwise_concordance'] == 0
    (state / 'task0_init101_seed12_candidate_1/summary.json').unlink()
    result = MODULE.summarize(tmp_path)['states']['state']
    assert 'random_candidate' not in result['metrics']
    assert 'progress_direct_minus_random_candidate' not in result['comparisons']
    assert 'progress_transfer_minus_progress_direct' in result['comparisons']
