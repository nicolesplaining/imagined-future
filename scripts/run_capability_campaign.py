#!/usr/bin/env python3
"""Bounded overnight exploration followed by a frozen, fresh-state evaluation."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from imagined_future.capability import freeze_json


PILOT_ARMS = [
    "native", "random4", "value4", "value5", "future_search4", "action_search4",
    "value4_all", "value4_wrist", "value4_primary", "value4_wrist_half",
    "value4_wrist_early", "self_clamp", "vision4", "vision4_wrist",
    "vision_feasible4", "future_gate_half", "future_gate_full", "current_gate_half",
]
FAMILIES = {
    "future_noise_search": ["future_search4"],
    "future_transfer": ["value4_all", "value4_wrist", "value4_wrist_half", "value4_wrist_early", "vision4_wrist"],
    "future_attention": ["future_gate_half", "future_gate_full"],
    "visual_selection": ["vision4", "vision_feasible4"],
}
CONTROLS = {
    "future_noise_search": ["future_random4", "action_search4", "value4"],
    "future_transfer": ["value4", "value5", "self_clamp", "value4_primary"],
    "future_attention": ["current_gate_half", "random_gate_half", "attention_identity"],
    "visual_selection": ["value4"],
}


def choose_validation_arms(rows, *, required_tasks):
    completed = {(r["task_id"], r["arm"]): r for r in rows if r.get("status") == "complete"}
    candidates = []
    for family, names in FAMILIES.items():
        eligible = []
        for name in names:
            if not all((task, name) in completed and (task, "native") in completed for task in required_tasks):
                continue
            effects = [float(completed[(t, name)]["success"]) - float(completed[(t, "native")]["success"])
                       for t in required_tasks]
            steps = [completed[(t, name)]["policy_steps"] for t in required_tasks]
            eligible.append({"arm": name, "family": family, "mean_paired_success_gain": float(np.mean(effects)),
                             "mean_policy_steps": float(np.mean(steps)), "tasks": list(required_tasks)})
        if eligible:
            candidates.append(sorted(eligible, key=lambda x: (-x["mean_paired_success_gain"], x["mean_policy_steps"], x["arm"]))[0])
    winners = sorted(candidates, key=lambda x: (-x["mean_paired_success_gain"], x["mean_policy_steps"], x["arm"]))[:2]
    if len(winners) < 2:
        winners = [{"arm": "future_search4", "family": "future_noise_search", "reason": "fixed fallback: pilot incomplete"},
                   {"arm": "value4_wrist", "family": "future_transfer", "reason": "fixed fallback: pilot incomplete"}]
    arms = ["native", "random4"]
    for winner in winners:
        arms.extend([winner["arm"], *CONTROLS[winner["family"]]])
        if winner["arm"].startswith("vision") and winner["family"] == "future_transfer":
            arms.append("vision4")
    return {"chosen": winners, "family_winners": candidates, "arms": list(dict.fromkeys(arms))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--pilot-hours", type=float, default=2.0)
    parser.add_argument("--pilot-tasks", type=int, nargs="+", default=[0, 4, 8, 9])
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[709, 719])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    protocol = {
        "scope": "adaptive exploratory campaign with independent validation states",
        "pilot_tasks": args.pilot_tasks, "pilot_state": 41, "pilot_seed": 701,
        "pilot_arms": PILOT_ARMS, "families": FAMILIES, "controls": CONTROLS,
        "selection_rule": "best mean paired success gain per family; tie by fewer steps, then arm name; advance two families",
        "validation_tasks": list(range(10)), "validation_state": 43,
        "validation_seeds": args.validation_seeds, "deadline_unix": args.deadline_unix,
        "pilot_hours": args.pilot_hours,
        "failure_rule": "retain errors; never treat an incomplete rollout as a success or failure; use fixed fallback if fewer than two families are fully evaluated",
    }
    protocol_path = args.output_dir / "campaign_protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise RuntimeError("campaign protocol changed")
    else:
        freeze_json(protocol_path, protocol)

    def run_stage(name, *, tasks, states, seeds, arms, hours):
        stage = args.output_dir / name
        command = [sys.executable, "-u", str(scripts / "run_capability_study.py"),
                   "--output-dir", str(stage), "--max-hours", str(round(hours, 6)),
                   "--task-ids", *map(str, tasks), "--initial-states", *map(str, states),
                   "--seeds", *map(str, seeds), "--arms", *arms]
        print("CAMPAIGN_STAGE " + json.dumps({"stage": name, "command": command}), flush=True)
        with (args.output_dir / f"{name}.log").open("a") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                return_code = process.wait(timeout=max(1, min(hours * 3600 + 120, args.deadline_unix - time.time())))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                return_code = -signal.SIGTERM
        freeze_json(args.output_dir / f"{name}_exit_{time.time_ns()}.json", {"return_code": return_code, "ended_at_unix": time.time()})
        subprocess.run([sys.executable, str(scripts / "summarize_capability_study.py"), str(stage)], check=True,
                       stdout=subprocess.DEVNULL)
        return [json.loads(p.read_text()) for p in stage.glob("*/summary.json") if ".interrupted_" not in p.parent.name]

    pilot = run_stage("pilot", tasks=args.pilot_tasks, states=[41], seeds=[701], arms=PILOT_ARMS,
                      hours=min(args.pilot_hours, max(0.01, (args.deadline_unix - time.time()) / 3600)))
    selection = choose_validation_arms(pilot, required_tasks=args.pilot_tasks)
    selection["frozen_at_unix"] = time.time()
    freeze_json(args.output_dir / "validation_selection.json", selection)
    print("CAMPAIGN_VALIDATION_SELECTION " + json.dumps(selection), flush=True)
    remaining = (args.deadline_unix - time.time() - 90) / 3600
    if remaining > .1:
        run_stage("validation", tasks=list(range(10)), states=[43], seeds=args.validation_seeds,
                  arms=selection["arms"], hours=remaining)
    freeze_json(args.output_dir / "campaign_finished.json", {"at_unix": time.time()})


if __name__ == "__main__":
    main()
