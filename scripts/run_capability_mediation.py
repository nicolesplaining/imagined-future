#!/usr/bin/env python3
"""Queue a controlled selection-by-pathway experiment behind the main campaign."""

import argparse
import fcntl
import json
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

from imagined_future.capability import arm_manifest, freeze_json, paired_success_interaction


ARMS = ["native", "value4_wrist", "random4_wrist", "value4_wrist_future_block",
        "random4_wrist_future_block", "value4_wrist_current_block", "random4_wrist_current_block"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--lock-file", type=Path, required=True)
    parser.add_argument("--max-hours", type=float, default=2)
    parser.add_argument("--shared-compute", action="store_true",
                        help="Use an independent lock while sharing the GPU with the main campaign.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    freeze_json(args.output_dir / "mediation_protocol.json", {
        "scope": "exploratory 2x3 selected/random donor by unblocked/future-blocked/current-blocked pathway",
        "tasks": [1, 3, 5, 7], "initial_state": 45, "seeds": [727, 733],
        "arms": arm_manifest(ARMS), "layer": 27,
        "content": "model-predicted wrist-camera future; replan and intervene at every query",
        "primary_comparison": "selected-minus-random gain without blocking minus selected-minus-random gain with future blocking",
        "disruption_control": "repeat the interaction with the same number of current-state frames blocked",
        "deadline_unix": args.deadline_unix, "maximum_hours": args.max_hours,
        "resource_rule": ("independent experiment lock; share GPU with the main campaign; wall-clock timing is not isolated"
                          if args.shared_compute else
                          "wait for the main campaign lock; run only within the remaining compute window"),
    })
    with args.lock_file.open("a") as lock:
        while True:
            if args.deadline_unix - time.time() < 900:
                freeze_json(args.output_dir / "skipped.json", {"reason": "less than 15 minutes remain before the compute deadline"})
                return
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(30)
        remaining = min(args.max_hours * 3600, args.deadline_unix - time.time() - 90)
        scripts = Path(__file__).resolve().parent
        command = [sys.executable, "-u", str(scripts / "run_capability_study.py"),
                   "--output-dir", str(args.output_dir / "rollouts"), "--max-hours", str(remaining / 3600),
                   "--task-ids", "1", "3", "5", "7", "--initial-states", "45", "--seeds", "727", "733",
                   "--arms", *ARMS]
        print("MEDIATION_START " + json.dumps(command), flush=True)
        with (args.output_dir / "rollouts.log").open("a") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=max(1, min(remaining + 120, args.deadline_unix - time.time())))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = -signal.SIGTERM
        rows = [json.loads(path.read_text()) for path in (args.output_dir / "rollouts").glob("*/summary.json")
                if ".interrupted_" not in path.parent.name]
        effects = {scope: paired_success_interaction(rows, selected="value4_wrist", random="random4_wrist",
                    blocked_selected=f"value4_wrist_{scope}_block", blocked_random=f"random4_wrist_{scope}_block")
                   for scope in ("future", "current")}
        freeze_json(args.output_dir / "mediation_results.json", {
            "scope": "exploratory controlled interactions; not a natural mediation percentage",
            "return_code": code, "finished_at_unix": time.time(), "effects": effects,
            "observed_records": len(rows), "prespecified_episodes": 56,
        })
        print("MEDIATION_FINISHED " + json.dumps(effects), flush=True)


if __name__ == "__main__":
    main()
