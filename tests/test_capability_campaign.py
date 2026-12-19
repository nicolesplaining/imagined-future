import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location("campaign", Path(__file__).parents[1] / "scripts/run_capability_campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


def test_incomplete_pilot_uses_frozen_fallback_instead_of_cherry_picking():
    rows = [{"task_id": 0, "arm": arm, "status": "complete", "success": True, "policy_steps": 16}
            for arm in ["native", "future_gate_full"]]
    result = campaign.choose_validation_arms(rows, required_tasks=[0, 4, 8, 9])
    assert [x["arm"] for x in result["chosen"]] == ["future_search4", "value4_wrist"]


def test_selection_uses_distinct_families_and_includes_matched_controls():
    rows = []
    for task in [0, 4, 8, 9]:
        for arm in ["native", "future_search4", "value4_wrist", "value4_all", "future_gate_half"]:
            rows.append({"task_id": task, "arm": arm, "status": "complete",
                         "success": arm in ["value4_wrist", "value4_all", "future_search4"],
                         "policy_steps": 200 if arm == "value4_wrist" else 300})
    result = campaign.choose_validation_arms(rows, required_tasks=[0, 4, 8, 9])
    assert [x["arm"] for x in result["chosen"]] == ["value4_wrist", "future_search4"]
    assert {"native", "random4", "value4", "value5", "self_clamp", "value4_primary", "future_random4", "action_search4"} <= set(result["arms"])
