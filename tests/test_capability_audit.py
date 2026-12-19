import json

import numpy as np

from imagined_future.capability import arm_manifest, freeze_json
from imagined_future.capability_audit import audit_run


def write_episode(root, arm="value4", *, change_native=False, execute_wrong=False):
    folder = root / arm
    query = folder / "query_000"
    query.mkdir(parents=True)
    definition = arm_manifest([arm])[0]
    count = definition["candidates"]
    actions = np.arange(count * 4, dtype=float).reshape(count, 2, 2)
    if change_native:
        actions[0] += 1
    selected = count - 1
    content = {"query": 0, "active_arm": definition, "selected": selected,
               "scores": list(range(count)), "predicted_values": list(range(count)),
               "selected_at_unix": 100}
    digest = freeze_json(query / "selection.json", content)
    freeze_json(query / "execution.json", {"selection_sha256": digest, "started_at_unix": 101,
                "endpoint": {"predicates": [{"value": False}]}, "success": False, "executed_steps": 2})
    np.savez(query / "predictions.npz", candidate_actions=actions,
             selected_actions=actions[0 if execute_wrong else selected])
    freeze_json(folder / "summary.json", {"task_id": 0, "initial_state_index": 41, "seed": 701,
                "initial_state_digest": "same", "status": "complete", "arm": arm,
                "queries": 1, "success": False})
    return query


def test_complete_matching_pools_and_selections_pass(tmp_path):
    write_episode(tmp_path, "value4")
    write_episode(tmp_path, "value5")
    report = audit_run(tmp_path)
    assert report["passed"]
    assert report["verified_selection_hashes"] == 2
    assert report["matched_initial_sampling_units"] == 1


def test_modified_selection_and_late_ranking_are_detected(tmp_path):
    query = write_episode(tmp_path)
    path = query / "selection.json"
    content = json.loads(path.read_text())
    content["selected_at_unix"] = 102
    path.write_text(json.dumps(content))
    report = audit_run(tmp_path)
    assert not report["passed"]
    assert any("changed after" in x["message"] for x in report["errors"])
    assert any("timestamp" in x["message"] for x in report["errors"])


def test_different_initial_candidate_and_wrong_execution_are_detected(tmp_path):
    write_episode(tmp_path, "value4")
    write_episode(tmp_path, "value5", change_native=True, execute_wrong=True)
    report = audit_run(tmp_path)
    assert not report["passed"]
    assert any("native first-query" in x["message"] for x in report["errors"])
    assert any("candidate pools" in x["message"] for x in report["errors"])
    assert any("different candidate" in x["message"] for x in report["errors"])
