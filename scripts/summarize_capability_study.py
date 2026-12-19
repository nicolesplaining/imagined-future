#!/usr/bin/env python3
"""Summarize completed capability episodes without treating retries as samples."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from imagined_future.capability import paired_success_difference
from imagined_future.completion_metrics import completion_budget_curves, paired_completion_efficiency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(p.read_text()) for p in sorted(args.run_dir.glob("*/summary.json"))
            if ".interrupted_" not in p.parent.name]
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    budget = protocol["max_policy_steps"]
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    arms = {}
    for name, records in by_arm.items():
        completed = [x for x in records if x["status"] == "complete"]
        states = defaultdict(list)
        for x in completed:
            states[(x["task_id"], x["initial_state_index"])].append(float(x["success"]))
        arms[name] = {
            "statuses": dict(Counter(x["status"] for x in records)),
            "completed_episodes": len(completed), "states": len(states),
            "successes": sum(x["success"] for x in completed),
            "state_mean_success": float(np.mean([np.mean(v) for v in states.values()])) if states else None,
            "mean_inference_calls": float(np.mean([x["inference_calls"] for x in completed])) if completed else None,
            "mean_elapsed_seconds": float(np.mean([x["elapsed_seconds"] for x in completed])) if completed else None,
        }
    contrasts, efficiency = [], []
    for control in ["native", "random2", "value2", "random4", "value4", "value5", "vision4", "action_search4", "future_random4", "current_gate_half", "random_gate_half", "self_clamp"]:
        if control not in arms:
            continue
        for treatment in arms:
            if treatment != control:
                contrasts.append(paired_success_difference(rows, treatment, control))
                efficiency.append(paired_completion_efficiency(rows, treatment, control, budget=budget))
    report = {
        "scope": "exploratory; paired rollout seeds averaged within state; no multiplicity-adjusted claims",
        "arms": arms, "contrasts": contrasts,
        "secondary_efficiency_contrasts": efficiency,
        "matched_completion_budget_curves": completion_budget_curves(rows, protocol["arms"], budget=budget),
        "errors": [{k: x.get(k) for k in ["task_id", "initial_state_index", "seed", "arm", "error"]}
                   for x in rows if x["status"] == "error"],
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output or args.run_dir / "aggregate_summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
