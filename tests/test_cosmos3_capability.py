import numpy as np
import pytest

from imagined_future.cosmos3_capability import choose_video_candidates, video_montage, save_npz


def test_selection_separates_visual_progress_plausibility_and_action_controls():
    actions = np.stack([np.zeros((32, 8)), np.ones((32, 8)), np.full((32, 8), 4)])
    scores = {"progress": [90, 80, 10], "feasible_progress": [9, 72, 10]}
    choice = choose_video_candidates(scores, actions, seed=11)
    assert choice["progress"] == 0
    assert choice["feasible"] == 1
    assert choice["action_medoid"] == 1
    assert choice == choose_video_candidates(scores, actions, seed=11)
    with pytest.raises(ValueError):
        choose_video_candidates(scores, actions[:2], seed=11)


def test_video_contact_sheet_preserves_temporal_and_candidate_identity():
    current = np.full((540, 640, 3), 7, dtype=np.uint8)
    videos = np.zeros((2, 33, 540, 640, 3), dtype=np.uint8)
    for candidate in range(2):
        for frame in (8, 16, 32):
            videos[candidate, frame] = candidate * 50 + frame
    montage = np.asarray(video_montage(current, videos, np.array([1, 0])))
    assert tuple(montage[100, 100]) == (7, 7, 7)
    assert tuple(montage[394, 100]) == (58, 58, 58)
    assert tuple(montage[394, 740]) == (82, 82, 82)
    assert tuple(montage[688, 420]) == (16, 16, 16)


def test_saved_payload_is_complete_without_partial_file(tmp_path):
    path = tmp_path / "predictions.npz"
    save_npz(path, actions=np.arange(12).reshape(3, 4))
    with np.load(path, allow_pickle=False) as payload:
        assert payload["actions"].sum() == 66
    assert not path.with_name(path.name + ".partial").exists()


def test_smoke_freezes_visual_choices_before_any_candidate_execution(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import torch
    from imagined_future import cosmos3_capability as study

    env = SimpleNamespace(device="cpu", steps=0)
    request = {"observation/image": np.zeros((540, 640, 3), dtype=np.uint8), "prompt": "put object in bowl"}
    def restore(_state):
        env.steps = 0
        return {}, {}
    def step(_action):
        assert (tmp_path / "selection.json").exists()
        env.steps += 1
        return {}, None, torch.tensor([env.steps == 5]), torch.tensor([False]), {}
    env.step = step
    class Client:
        client = None
        def infer(self, payload):
            seed = payload["research_seed"]
            action = np.full((32, 8), seed / 1000, dtype=np.float32)
            response = {"research_id": payload["research_id"], "research_state_hash": "same-state",
                        "research_future_hash": str(seed), "action": action,
                        "research_action_donor_projection": float('nan'),
                        "research_maximum_action_input_error": 0, "research_maximum_action_output_error": 0}
            if payload.get("research_return_video"):
                response["video"] = np.zeros((33, 540, 640, 3), dtype=np.uint8)
            return response
        def _postprocess_chunk(self, action):
            return action
    client = Client()
    client.client = client
    def rank(_self, _montage, order, _prompt, **_kwargs):
        assert env.steps == 0
        return {"progress": [10, 90], "feasible_progress": [10, 81], "display_order": order.tolist()}
    monkeypatch.setattr(study.VisionFutureRanker, "rank_montage", rank)
    args = SimpleNamespace(output_dir=tmp_path, branch_seeds=[811, 821], capability_recipient_seed=829,
                           task="FakeTask", capability_task_id=0, branch_step=0, continuation_seeds=[941],
                           selection_max_steps=900, capability_smoke=True, capability_deadline_unix=float("inf"))
    study.run_prospective_capability(args=args, get_env=lambda: env, restore=restore, pack=lambda _obs: request,
                                    client=client, branch_state={}, initial_request=request, instruction="task",
                                    study_id="test", environment_seed=101,
                                    restore_audit={'prefix_maximum_state_error': 0, 'state_digests': ['same'] * 3,
                                                   'image_maximum_absolute_errors': [0, 2, 0]},
                                    progress=lambda *_a, **_k: None)
    selection = json.loads((tmp_path / "selection.json").read_text())
    summaries = [json.loads(p.read_text()) for p in tmp_path.glob("task*/summary.json")]
    assert selection["choices"]["progress"] == 1
    assert len(summaries) == 2 and all(r["status"] == "smoke" and r["success"] for r in summaries)
    assert json.loads((tmp_path / 'intervention_metadata.json').read_text())['self_clamp']['research_action_donor_projection'] is None
    for execution in tmp_path.glob("task*/query_*/execution.json"):
        assert json.loads(execution.read_text())["started_at_unix"] > selection["frozen_at_unix"]
        with np.load(execution.with_suffix('.npz'), allow_pickle=False) as payload:
            assert payload['frame_steps'].tolist() == [4]
    from imagined_future.cosmos3_capability_audit import audit_state
    report = audit_state(tmp_path)
    assert report['passed'] and report['terminal_episodes'] == 2
    assert report['warnings']  # Renderer variation is disclosed, not called a state mismatch.
    execution = next(tmp_path.glob('task*/query_*/execution.json'))
    record = json.loads(execution.read_text())
    record['started_at_unix'] = selection['frozen_at_unix'] - 1
    execution.write_text(json.dumps(record))
    report = audit_state(tmp_path)
    assert not report['passed']
    assert any('not frozen before execution' in item for item in report['issues'])


def test_ranking_diagnostics_distinguish_ties_from_failed_discrimination():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[1] / 'scripts/summarize_cosmos3_capability.py'
    spec = importlib.util.spec_from_file_location('cosmos3_analysis', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    selection = {'scores': {'progress': [90, 50, 10], 'feasible_progress': [20, 20, 20]},
                 'choices': {'progress': 0, 'feasible': 1}}
    report = module.ranking_diagnostics(selection, [1, .5, 0], [90, 450, 900])
    assert report['scores']['progress']['pairwise_concordance'] == 1
    assert report['scores']['feasible']['pairwise_concordance'] == .5
    assert report['scores']['feasible']['top_tie_count'] == 3
    assert report['scores']['feasible']['best_observed_minus_selected'] == .5
    assert report['scores']['progress']['completion_pairwise_concordance'] == 1
    assert report['scores']['feasible']['completion_pairwise_concordance'] == .5
    assert module.ranking_diagnostics(selection, [1, 1, 1])['scores']['progress']['pairwise_concordance'] is None
