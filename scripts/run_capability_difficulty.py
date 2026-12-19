#!/usr/bin/env python3
"""Screen native difficulty, freeze conditions, then compare on fresh seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from imagined_future.capability import freeze_json
from imagined_future.capability_difficulty import native_evidence, qualifies, validate_design


def key(condition):
    return f"task{condition['task_id']}_init{condition['initial_state_index']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpus', nargs=2, default=['0', '1'])
    args = parser.parse_args()
    design_bytes = args.design.read_bytes()
    design = json.loads(design_bytes)
    validate_design(design)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    freeze_json(root / 'campaign_protocol.json', {
        'design': design, 'design_sha256': hashlib.sha256(design_bytes).hexdigest(),
        'started_at_unix': time.time(), 'gpus': args.gpus,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    scripts = Path(__file__).resolve().parent

    def job(condition, seeds, arms, output, gpu, deadline):
        available = deadline - time.time()
        if available < 60:
            return {'status': 'unstarted', 'reason': 'time budget', 'output': str(output.relative_to(root))}
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', str(scripts / 'run_capability_study.py'),
                   '--output-dir', str(output), '--suite', design['suite'],
                   '--task-ids', str(condition['task_id']), '--initial-states', str(condition['initial_state_index']),
                   '--seeds', *map(str, seeds), '--arms', *arms,
                   '--max-policy-steps', str(design['max_policy_steps']),
                   '--max-hours', str(max(1, available - 30) / 3600)]
        freeze_json(output.with_suffix('.launch.json'), {
            'command': command, 'gpu': gpu, 'started_at_unix': time.time(), 'deadline_unix': deadline})
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        with output.with_suffix('.log').open('x') as stream:
            process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=available)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = -signal.SIGTERM
        result = {'return_code': code, 'output': str(output.relative_to(root)), 'finished_at_unix': time.time()}
        freeze_json(output.with_suffix('.result.json'), result)
        return result

    screen_deadline = min(time.time() + design['screen_max_seconds'], design['generation_deadline_unix'])

    def calibrate_worker(worker):
        results = []
        for condition in design['conditions'][worker::2]:
            folder = root / 'screen' / key(condition)
            launch = job(condition, design['screen_seeds'], ['native'], folder, args.gpus[worker], screen_deadline)
            evidence = native_evidence(folder, condition, design['screen_seeds'])
            confirmation = None
            if qualifies(evidence, 2, 5):
                confirm_folder = root / 'confirmation' / key(condition)
                job(condition, design['confirmation_seeds'], ['native'], confirm_folder,
                    args.gpus[worker], screen_deadline)
                confirmation = native_evidence(confirm_folder, condition, design['confirmation_seeds'])
            item = {'condition': condition, 'screen': evidence, 'confirmation': confirmation,
                    'qualified': confirmation is not None and qualifies(confirmation, 1, 3), 'launch': launch}
            freeze_json(root / 'calibration' / (key(condition) + '.json'), item)
            results.append(item)
        return results

    with ThreadPoolExecutor(max_workers=2) as pool:
        worker_results = list(pool.map(calibrate_worker, range(2)))
    indexed = {key(row['condition']): row for group in worker_results for row in group}
    calibration = [indexed[key(condition)] for condition in design['conditions']]
    selected = [row['condition'] for row in calibration if row['qualified']][:design['max_conditions']]
    # Prespecified priority order resolves excess eligible conditions, never treatment results.
    selection = {'selected_conditions': selected, 'calibration': calibration,
                 'selected_at_unix': time.time(), 'treatment_outcomes_used': False,
                 'rule': '2-5 native successes/8 screen seeds AND 1-3/4 independent confirmation seeds; first two qualifying conditions in frozen priority order.',
                 'scope': 'Native-difficulty-enriched conditions; fresh evaluation seeds must independently establish baseline difficulty.'}
    selection_hash = freeze_json(root / 'selection.json', selection)
    if not selected:
        freeze_json(root / 'campaign_finished.json', {
            'status': 'no_qualifying_condition', 'selection_sha256': selection_hash, 'finished_at_unix': time.time()})
        return
    half = len(design['evaluation_seeds']) // 2
    evaluation = []
    for worker in range(2):
        condition = selected[worker] if len(selected) == 2 else selected[0]
        seeds = design['evaluation_seeds'][worker * half:(worker + 1) * half]
        evaluation.append({'condition': condition, 'seeds': seeds, 'gpu': args.gpus[worker],
                           'output': f'evaluation/{key(condition)}/shard{worker}'})
    freeze_json(root / 'evaluation_plan.json', {'selection_sha256': selection_hash,
                'jobs': evaluation, 'arms': design['arms'], 'planned_trials': len(design['evaluation_seeds']) * len(design['arms']),
                'frozen_at_unix': time.time()})

    def evaluate(item):
        return job(item['condition'], item['seeds'], design['arms'], root / item['output'],
                   item['gpu'], design['generation_deadline_unix'])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(evaluate, evaluation))
    freeze_json(root / 'campaign_finished.json', {
        'status': 'finished', 'selection_sha256': selection_hash,
        'evaluation_jobs': results, 'finished_at_unix': time.time()})


if __name__ == '__main__':
    main()
