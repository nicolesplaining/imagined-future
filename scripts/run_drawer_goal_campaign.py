#!/usr/bin/env python3
"""Run a frozen two-GPU comparison of explicit-goal selection and insertion."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--critic', type=Path, required=True)
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    if hashlib.sha256(args.critic.read_bytes()).hexdigest() != design['critic_sha256']:
        raise ValueError('critic differs from frozen design')
    if len(set(design['seeds'])) != len(design['seeds']) or len(set(design['arms'])) != len(design['arms']):
        raise ValueError('duplicate seeds or arms')
    for gate in design['required_gate_files']:
        result = json.loads((args.output / gate['path']).read_text())
        if result[gate['field']] is not True:
            raise ValueError('required scorer or smoke validation failed')
    freeze_json(args.output / 'campaign_protocol.json', {
        'design': design, 'design_sha256': hashlib.sha256(args.design.read_bytes()).hexdigest(),
        'started_at_unix': time.time(), 'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    scripts = Path(__file__).resolve().parent

    def worker(gpu):
        seeds = design['seeds'][gpu::2]
        output = args.output / 'evaluation' / f'shard{gpu}'
        output.parent.mkdir(parents=True, exist_ok=True)
        available = design['generation_deadline_unix'] - time.time()
        if available < 60:
            return {'status': 'unstarted', 'gpu': gpu, 'reason': 'time budget'}
        command = [sys.executable, '-u', str(scripts / 'run_capability_study.py'),
                   '--output-dir', str(output), '--suite', 'libero_10', '--task-ids', '3',
                   '--initial-states', str(design['initial_state_index']), '--seeds', *map(str, seeds),
                   '--arms', *design['arms'], '--drawer-critic', str(args.critic),
                   '--drawer-reference', str(args.output / 'scorer_reference.png'),
                   '--drawer-cache', str(args.output / 'online_ranker_cache'),
                   '--drawer-model', design['language_model'],
                   '--max-drawer-requests', str(design['max_language_requests']),
                   '--max-policy-steps', str(design['max_policy_steps']),
                   '--max-hours', str(max(1, available - 30) / 3600)]
        launch = {'command': command, 'gpu': gpu, 'seeds': seeds, 'started_at_unix': time.time(),
                  'deadline_unix': design['generation_deadline_unix']}
        freeze_json(output.with_suffix('.launch.json'), launch)
        with output.with_suffix('.log').open('x') as stream:
            process = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            freeze_json(output.with_suffix('.process.json'), {'pid': process.pid, 'started_at_unix': time.time()})
            try:
                code = process.wait(timeout=available)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait()
                code = -signal.SIGTERM
        result = {'gpu': gpu, 'return_code': code, 'finished_at_unix': time.time()}
        freeze_json(output.with_suffix('.result.json'), result)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [0, 1]))
    freeze_json(args.output / 'campaign_finished.json', {'workers': results, 'finished_at_unix': time.time()})


if __name__ == '__main__':
    main()
