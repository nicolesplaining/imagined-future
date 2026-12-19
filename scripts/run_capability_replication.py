#!/usr/bin/env python3
"""Freeze a fresh-task replication of the exploratory pathway efficiency result."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from imagined_future.capability import arm_manifest, freeze_json


TASKS = [0, 2, 4, 6, 8, 9]
SEEDS = [743, 751]
ARMS = ['native', 'random4', 'value4', 'value5', 'value4_wrist', 'random4_wrist',
        'value4_wrist_future_block', 'random4_wrist_future_block',
        'value4_wrist_current_block', 'random4_wrist_current_block']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--lock-file', type=Path, required=True)
    parser.add_argument('--max-hours', type=float, default=3)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = args.lock_file.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scripts = Path(__file__).resolve().parent
    freeze_json(args.output_dir / 'replication_protocol.json', {
        'scope': 'Prospectively frozen replication following the post-hoc completion-cost finding in mediation_v2; no success benefit was observed in that discovery study.',
        'discovery_run': 'mediation_v2', 'discovery_tasks': [1, 3, 5, 7],
        'tasks': TASKS, 'task_selection': 'all six LIBERO-10 tasks excluded from the pathway discovery study',
        'initial_state': 47, 'seeds': SEEDS, 'arms': arm_manifest(ARMS), 'prespecified_episodes': 120,
        'primary_capability_metric': 'restricted completion action steps; failures cost 520, runtime errors excluded and reported',
        'required_success_reporting': 'Report task-success differences alongside costs; ceiling results do not establish equivalence or noninferiority.',
        'primary_cost_comparisons': [
            ['value4_wrist_future_block', 'value4_wrist'],
            ['value4_wrist_future_block', 'native'],
            ['value4_wrist_future_block', 'value5'],
            ['value4_wrist_future_block', 'value4_wrist_current_block'],
        ],
        'mechanistic_comparison': 'Selected-minus-random completion-cost saving under future blocking minus that under current-state blocking, on the same state/seed units.',
        'directional_hypothesis': 'Future blocking reduces the selected-future slowdown observed in discovery; direct and current-state controls may explain any apparent advantage.',
        'direct_action_controls': 'value4 executes the selected donor action; random4 samples from the same four; value5 matches the five inference calls per query of transfer conditions.',
        'compute_reporting': 'Report actual inference-call counts. Physical-step efficiency is not wall-clock or FLOP efficiency; the GPU is shared.',
        'layer': 27, 'intervention': 'unchanged wrist-future transplant plus future/current key blocking at every policy query',
        'analysis_unit': 'physical state, with matched rollout seeds averaged within state; all ten arms required for primary comparisons',
        'statistical_scope': 'Small-sample replication; report all state effects and descriptive bootstrap intervals, without multiplicity-adjusted significance claims.',
        'failure_rule': 'No outcome-dependent tuning or trial replacement. Preserve runtime errors and incomplete coverage.',
        'deadline_unix': args.deadline_unix, 'maximum_hours': args.max_hours,
        'resource_rule': 'independent experiment lock; existing H100 shared with original campaign and Cosmos 3 server',
        'frozen_at_unix': time.time(),
    })
    remaining = min(args.max_hours * 3600, args.deadline_unix - time.time() - 90)
    if remaining < 900:
        freeze_json(args.output_dir / 'replication_results.json', {'status': 'skipped',
                    'reason': 'less than 15 minutes remain', 'prespecified_episodes': 120})
        return
    command = [sys.executable, '-u', str(scripts / 'run_capability_study.py'),
               '--output-dir', str(args.output_dir / 'rollouts'), '--max-hours', str(remaining / 3600),
               '--task-ids', *map(str, TASKS), '--initial-states', '47', '--seeds', *map(str, SEEDS),
               '--arms', *ARMS]
    print('REPLICATION_START ' + json.dumps(command), flush=True)
    with (args.output_dir / 'rollouts.log').open('w') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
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
    rows = [json.loads(path.read_text()) for path in (args.output_dir / 'rollouts').glob('*/summary.json')
            if '.interrupted_' not in path.parent.name]
    freeze_json(args.output_dir / 'replication_results.json', {
        'return_code': code, 'finished_at_unix': time.time(), 'observed_records': len(rows),
        'prespecified_episodes': 120, 'completed_episodes': sum(row['status'] == 'complete' for row in rows),
        'runtime_errors': sum(row['status'] == 'error' for row in rows),
    })
    subprocess.run([sys.executable, str(scripts / 'summarize_capability_mediation.py'), str(args.output_dir)], check=True)


if __name__ == '__main__':
    main()
