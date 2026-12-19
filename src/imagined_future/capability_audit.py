"""Check prospective experiment artifacts independently of the rollout process."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def audit_run(root: Path, *, include_pixels: bool = True) -> dict:
    errors, warnings, diagnostics = [], [], []
    initial_states, first_actions, candidate_prefixes = {}, {}, {}
    statuses = Counter()
    verified_selections = 0

    def error(path, message):
        errors.append({"path": str(path.relative_to(root)), "message": message})

    for summary_path in sorted(root.glob("*/summary.json")):
        if ".interrupted_" in summary_path.parent.name:
            continue
        episode = json.loads(summary_path.read_text())
        statuses[episode["status"]] += 1
        physical_key = (episode["task_id"], episode["initial_state_index"])
        sampling_key = (*physical_key, episode["seed"])
        digest = episode.get("initial_state_digest")
        if digest is not None:
            if physical_key in initial_states and initial_states[physical_key] != digest:
                error(summary_path, "physical initial state differs across arms or seeds")
            initial_states.setdefault(physical_key, digest)
        query_paths = sorted(summary_path.parent.glob("query_*/selection.json"))
        completed_queries = 0
        for selection_path in query_paths:
            selection_bytes = selection_path.read_bytes()
            selection = json.loads(selection_bytes)
            query_dir = selection_path.parent
            execution_path = query_dir / "execution.json"
            if not execution_path.exists():
                warnings.append({"path": str(query_dir.relative_to(root)), "message": "selection has no completed execution"})
                continue
            execution = json.loads(execution_path.read_text())
            completed_queries += 1
            if execution["selection_sha256"] != hashlib.sha256(selection_bytes).hexdigest():
                error(selection_path, "selection changed after execution was authorized")
            else:
                verified_selections += 1
            if selection["selected_at_unix"] > execution["started_at_unix"]:
                error(selection_path, "selection timestamp follows execution start")
            arm = selection["active_arm"]
            if arm["transfer"] != "none" and not execution.get("clamp"):
                error(execution_path, "requested content intervention has no clamp audit")
            if arm.get("attention_scope", "none") != "none" and not execution.get("attention"):
                error(execution_path, "requested pathway intervention has no attention audit")
            chosen = selection["selected"]
            scores = np.asarray(selection["scores"], dtype=float)
            if not 0 <= chosen < len(scores) or not np.isfinite(scores).all():
                error(selection_path, "selected index or scores are invalid")
                continue
            if arm["scorer"] != "random" and scores[chosen] != scores.max():
                error(selection_path, "selected candidate does not maximize the frozen score")
            for noise in selection.get("candidate_noise_audits", ()):
                if noise and noise["maximum_nonselected_noise_error"] != 0:
                    error(selection_path, "candidate search changed an unselected noise coordinate")
            prediction_path = query_dir / "predictions.npz"
            if not prediction_path.exists():
                error(query_dir, "completed execution lacks saved predictions")
                continue
            with np.load(prediction_path, allow_pickle=False) as prediction:
                candidate_actions = prediction["candidate_actions"]
                executed_actions = prediction["selected_actions"]
                if len(candidate_actions) != len(scores):
                    error(prediction_path, "candidate count differs from score count")
                    continue
                if arm["transfer"] == "none" and arm.get("attention_scope", "none") == "none":
                    if not np.array_equal(executed_actions, candidate_actions[chosen]):
                        error(prediction_path, "direct selection executed a different candidate's action")
                if arm.get("attention_scope") == "identity":
                    if arm["transfer"] == "none" and not np.array_equal(executed_actions, candidate_actions[0]):
                        error(prediction_path, "attention identity changed native actions")
                    if arm["transfer"] != "none" and (execution.get("attention") or {}).get("identity_action_maximum_error") != 0:
                        error(prediction_path, "attention identity changed transplanted actions")
                if selection["query"] == 0:
                    reference = first_actions.setdefault(sampling_key, candidate_actions[0].copy())
                    if not np.array_equal(reference, candidate_actions[0]):
                        error(prediction_path, "native first-query action differs across matched arms")
                    prefix_key = (*sampling_key, arm["noise_scope"])
                    previous = candidate_prefixes.get(prefix_key)
                    if previous is not None:
                        count = min(len(previous), len(candidate_actions))
                        if not np.array_equal(previous[:count], candidate_actions[:count]):
                            error(prediction_path, "matched first-query candidate pools differ")
                    if previous is None or len(candidate_actions) > len(previous):
                        candidate_prefixes[prefix_key] = candidate_actions.copy()
                native = candidate_actions[0].astype(float)
                donor = candidate_actions[chosen].astype(float)
                actual = executed_actions.astype(float)
                delta = donor - native
                norm_squared = float(np.square(delta).sum())
                cosine = None
                projected = None
                displacement = actual - native
                if norm_squared > 1e-12:
                    projected = float((displacement * delta).sum() / norm_squared)
                    denominator = np.linalg.norm(displacement) * np.sqrt(norm_squared)
                    if denominator > 1e-12:
                        cosine = float((displacement * delta).sum() / denominator)
                record = {
                    "episode": summary_path.parent.name, "query": selection["query"],
                    "task_id": episode["task_id"], "initial_state_index": episode["initial_state_index"],
                    "seed": episode["seed"], "arm": episode["arm"], "selected": chosen,
                    "candidate_count": len(candidate_actions), "episode_status": episode["status"],
                    "episode_success": episode.get("success"),
                    "selected_predicted_value": selection["predicted_values"][chosen],
                    "candidate_value_range": float(np.ptp(selection["predicted_values"])),
                    "action_l2_from_native": float(np.linalg.norm(displacement)),
                    "action_l2_to_selected": float(np.linalg.norm(actual - donor)),
                    "projection_toward_selected": projected, "cosine_toward_selected": cosine,
                    "selected_equals_native": bool(norm_squared <= 1e-12),
                    "achieved_goal_fraction": float(np.mean([x["value"] for x in execution["endpoint"]["predicates"]])),
                    "chunk_success": execution["success"], "executed_steps": execution["executed_steps"],
                }
                # This is a descriptive pixel discrepancy, not a task-progress score.
                executed_path = query_dir / "execution.npz"
                if include_pixels and executed_path.exists() and execution["executed_steps"] == len(executed_actions):
                    with np.load(executed_path, allow_pickle=False) as executed:
                        for view in ("primary", "wrist"):
                            future = prediction[f"predicted_{view}"][chosen].astype(float)
                            observed = executed[f"endpoint_{view}"].astype(float)
                            if future.shape == observed.shape:
                                record[f"selected_future_{view}_pixel_mae"] = float(np.abs(future - observed).mean())
                diagnostics.append(record)
        if episode["status"] in {"complete", "smoke"} and completed_queries != episode["queries"]:
            error(summary_path, "completed query count differs from episode record")
    return {
        "scope": "artifact integrity and descriptive diagnostics; projections are not donor-specific causal effects",
        "pixel_metric_scope": "selected predicted frame versus actual endpoint; transfer arms execute recomputed actions, not the donor action",
        "pixel_diagnostics_included": include_pixels,
        "episode_statuses": dict(statuses), "verified_selection_hashes": verified_selections,
        "physical_states": len(initial_states), "matched_initial_sampling_units": len(first_actions),
        "passed": not errors, "errors": errors, "warnings": warnings, "queries": diagnostics,
    }
