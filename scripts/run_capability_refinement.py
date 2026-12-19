#!/usr/bin/env python3
"""Freeze a fresh-state, equal-generation-budget test of future self-refinement."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from imagined_future.capability import arm_manifest, freeze_json


TASKS = list(range(10))
SEEDS = [773, 787]
ARMS = ['native', 'random2', 'value2', 'self_refine2', 'self_wrist2', 'self_primary2']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--discovery-snapshot', type=Path, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--lock-file', type=Path, required=True)
    parser.add_argument('--max-hours', type=float, default=2.5)
    args = parser.parse_args()
    if args.max_hours <= 0:
        parser.error('max-hours must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = args.lock_file.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    discovery = json.loads(args.discovery_snapshot.read_text())
    discovery_hash = freeze_json(args.output_dir / 'discovery_snapshot.json', discovery)
    scripts = Path(__file__).resolve().parent
    freeze_json(args.output_dir / 'refinement_protocol.json', {
        'scope': 'Prospective fresh-state follow-up motivated by a post-hoc observation in the ongoing original validation; not part of the original confirmatory family.',
        'discovery': 'At task1/init43, native failed both validation seeds, while wrist donor transfer, direct value selection, and self-clamping each succeeded in both. This does not isolate donor quality; test self-conditioning separately.',
        'discovery_snapshot_sha256': discovery_hash,
        'tasks': TASKS, 'task_selection': 'all ten LIBERO-10 tasks, without screening',
        'initial_state': 49, 'seeds': SEEDS, 'arms': arm_manifest(ARMS), 'prespecified_episodes': 120,
        'primary_metric': 'environment task success within 520 executed policy steps',
        'primary_success_comparisons': [[arm, control]
            for arm in ['self_refine2', 'self_wrist2', 'self_primary2']
            for control in ['native', 'random2', 'value2']],
        'secondary_modality_comparisons': [['self_wrist2', 'self_primary2'], ['self_refine2', 'self_wrist2']],
        'secondary_metrics': 'Failure-penalized completion cost (520 for task failures), actual executed steps, and actual inference calls. Runtime errors and missing trials are reported separately, never imputed as task failures.',
        'generation_budget': 'Each self arm generates one native action/future and then regenerates with its own future coordinates clamped: exactly two generations per query. random2/value2 generate two native candidates and execute one: also two. native uses one.',
        'self_content': 'self_refine2 clamps all future slots (proprioception and both cameras); self_wrist2 and self_primary2 clamp only the corresponding predicted image. No donor action selection in any self arm.',
        'intervention': 'At every closed-loop policy query, reuse the native recipient noise seed and enforce its own clean future through all denoising evaluations. This is inference-time refinement, not a test of natural mediation or one-shot insertion.',
        'hypothesis': 'Explicit self-future conditioning may improve closed-loop behavior; equal-budget direct selection and camera variants test alternative explanations. No benefit is assumed.',
        'analysis_unit': 'physical state, averaging both matched continuation seeds; primary campaign summary requires all six arms and both seeds per state',
        'statistical_scope': 'Ten states, exploratory follow-up; descriptive state-bootstrap intervals and complete state effects, without multiplicity-adjusted significance claims.',
        'failure_rule': 'No outcome-dependent tuning, task selection, or trial replacement.',
        'resource_rule': 'Existing H100 only, shared with original studies; no extension of the campaign compute cutoff.',
        'deadline_unix': args.deadline_unix, 'maximum_hours': args.max_hours,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'frozen_at_unix': time.time(),
    })
    remaining = min(args.max_hours * 3600, args.deadline_unix - time.time() - 120)
    if remaining < 900:
        freeze_json(args.output_dir / 'refinement_results.json', {
            'status': 'skipped', 'reason': 'less than 15 minutes remain', 'prespecified_episodes': 120})
        return
    command = [sys.executable, '-u', str(scripts / 'run_capability_study.py'),
               '--output-dir', str(args.output_dir / 'rollouts'), '--max-hours', str(remaining / 3600),
               '--task-ids', *map(str, TASKS), '--initial-states', '49', '--seeds', *map(str, SEEDS),
               '--arms', *ARMS]
    print('REFINEMENT_START ' + json.dumps(command), flush=True)
    with (args.output_dir / 'rollouts.log').open('w') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=max(1, min(remaining + 90, args.deadline_unix - time.time())))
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
    freeze_json(args.output_dir / 'refinement_results.json', {
        'return_code': code, 'finished_at_unix': time.time(), 'observed_records': len(rows),
        'prespecified_episodes': 120, 'completed_episodes': sum(row['status'] == 'complete' for row in rows),
        'runtime_errors': sum(row['status'] == 'error' for row in rows),
    })
    subprocess.run([sys.executable, str(scripts / 'summarize_capability_study.py'),
                    str(args.output_dir / 'rollouts')], check=True)


if __name__ == '__main__':
    main()
