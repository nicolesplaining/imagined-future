#!/usr/bin/env python3
"""Retrospective task-held-out future ranking; never train on evaluation-task outcomes."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from imagined_future.capability import freeze_json
from imagined_future.future_calibration import crossfit_predictions, evaluate_predictions, load_pool


def summarize(rows):
    comparisons = [("future_plus_action_ridge", "action_only_ridge"),
                   ("future_only_ridge", "random"), ("nearest_goal", "random"),
                   ("action_consensus", "random"), ("action_only_ridge", "random"),
                   ("future_plus_action_ridge", "random")]
    report = {}
    for block in sorted(set(row["block"] for row in rows)):
        block_rows = [row for row in rows if row["block"] == block]
        task_values = defaultdict(list)
        for row in block_rows:
            task_values[row["task"]].append(row["success"])
        methods = list(block_rows[0]["success"])
        by_task = {task: {method: float(np.mean([x[method] for x in values])) for method in methods}
                   for task, values in task_values.items()}
        contrasts = {}
        for treatment, control in comparisons:
            effects = np.array([values[treatment] - values[control] for values in by_task.values()])
            draws = np.random.default_rng(1901).choice(effects, size=(10000, len(effects))).mean(1)
            contrasts[f"{treatment}_minus_{control}"] = {
                "task_balanced_mean": float(effects.mean()),
                "descriptive_task_bootstrap_95ci": np.quantile(draws, [.025, .975]).tolist(),
                "positive_tasks": int((effects > 1e-12).sum()), "tasks": len(effects),
            }
        report[block] = {"states": len(block_rows), "tasks": len(by_task), "per_task_success": by_task,
                         "task_balanced_success": {method: float(np.mean([r[method] for r in by_task.values()]))
                                                   for method in methods}, "contrasts": contrasts}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=Path("results/cosmos3_selection_v1"))
    parser.add_argument("--replication-root", type=Path, default=Path("results/cosmos3_selection_v1_block2"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.output_dir / "protocol.json").read_text())
    for name, expected in protocol["input_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"input changed after protocol freeze: {name}")
    errors, by_root = [], {}
    for root in [args.training_root, args.replication_root]:
        pools = []
        for path in sorted(root.glob("*/summary.json")):
            try:
                pools.append(load_pool(path))
            except (ValueError, KeyError, OSError) as error:
                errors.append({"path": str(path), "error": str(error)})
        by_root[str(root)] = pools
    training = by_root[str(args.training_root)]
    all_pools = training + by_root[str(args.replication_root)]
    predictions = crossfit_predictions(training, all_pools, regularization=protocol["regularization"])
    predictions["source_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path(__file__), Path(__file__).resolve().parents[1] / "src/imagined_future/future_calibration.py"]}
    freeze_json(args.output_dir / "frozen_crossfit_predictions.json", predictions)
    rows = evaluate_predictions(predictions["predictions"], all_pools)
    result = {"scope": protocol["scope"], "blocks": summarize(rows), "rows": rows, "errors": errors,
              "limitations": ["Retrospective archive analysis; no new robot executions.",
                              "Every model excludes all training outcomes from its evaluation task.",
                              "Block2 repeats physical states, with changed native draws and continuation seeds.",
                              "Intervals condition on fitted cross-validation models and omit fitting uncertainty.",
                              "Selection can improve even without consequence reasoning; action-only controls remain necessary."]}
    freeze_json(args.output_dir / "calibration_results.json", result)
    print(json.dumps({"blocks": result["blocks"], "errors": errors}, indent=2))


if __name__ == "__main__":
    main()
