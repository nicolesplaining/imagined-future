#!/usr/bin/env python3
"""Run a frozen Cosmos 3 capability protocol with an isolated RoboLab container."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import subprocess
import threading
import time
from pathlib import Path

from imagined_future.capability import freeze_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--recorded-root', type=Path, required=True)
    parser.add_argument('--api-key-file', type=Path, required=True)
    parser.add_argument('--image', default='robolab:overnight-2026-09-03')
    parser.add_argument('--port', type=int, default=8013)
    parser.add_argument('--warp-package', type=Path)
    parser.add_argument('--kit-cache', type=Path)
    parser.add_argument('--workers', type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    protocol = json.loads((args.output_dir / 'campaign_protocol.json').read_text())
    deadline = float(protocol['deadline_unix'])
    tasks, branch_steps = protocol['tasks_in_order'], protocol['branch_steps']
    if len(tasks) != len(branch_steps) or len(set(tasks)) != len(tasks):
        raise ValueError('invalid fixed task plan')
    for task in tasks:
        path = args.recorded_root / f"seed_{protocol['environment_seed']}" / task
        if not all((path / name).is_file() for name in ['run_0.hdf5', 'env_cfg.json']):
            raise FileNotFoundError(f'missing recorded input for {task}')
        if (args.output_dir / task).exists():
            raise FileExistsError(f'refusing to mix process blocks in existing state directory: {task}')
    freeze_json(args.output_dir / 'execution_resources.json', {
        'simulator_workers': args.workers, 'shared_simulator_gpu': args.workers > 1,
        'ordering': 'fixed task queue; next task starts when a worker is available, independent of outcome',
        'deadline_unix': deadline, 'created_at_unix': time.time(),
    })
    results = []
    unhealthy = threading.Event()

    def run_state(task_id, task, branch_step):
        if time.time() >= deadline - 180 or unhealthy.is_set():
            result = {'task': task, 'status': 'skipped', 'reason': 'deadline or previous runtime failure'}
            freeze_json(args.output_dir / f'exit_{task_id}.json', result)
            return result
        state = args.output_dir / task
        if state.exists():
            raise FileExistsError(f'refusing to mix process blocks in existing state directory: {state}')
        container = f'imagined-cosmos3-capability-{task_id}'
        runtime_mounts = []
        if args.warp_package:
            if not (args.warp_package / '__init__.py').is_file():
                raise FileNotFoundError('missing complete Warp compatibility package')
            runtime_mounts.extend(['-v', str(args.warp_package.resolve()) +
                                   ':/isaac-sim/extscache/omni.warp.core-1.7.1+lx64/warp:ro'])
        if args.kit_cache:
            args.kit_cache.mkdir(parents=True, exist_ok=True)
            runtime_mounts.extend(['-v', str(args.kit_cache.resolve()) + ':/isaac-sim/kit/cache'])
        command = ['sudo', 'docker', 'run', '--rm', '--name', container, '--runtime=nvidia',
                   '--gpus', 'all', '--network', 'host', '--ipc', 'host',
                   '-e', 'ACCEPT_EULA=Y', '-e', 'OMNI_KIT_ACCEPT_EULA=YES',
                   '-e', 'VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json',
                   '-e', 'PYTHONPATH=/research/src:/workspace/robolab',
                   '-e', 'OPENAI_API_KEY_FILE=/run/imagined-openai-key',
                   '-v', str(args.code_root.resolve()) + ':/research:ro',
                   '-v', str(args.output_dir) + ':' + str(args.output_dir),
                   '-v', str(args.recorded_root.resolve()) + ':/recorded_inputs:ro',
                   '-v', str(args.api_key_file.resolve()) + ':/run/imagined-openai-key:ro',
                   *runtime_mounts,
                   '--workdir', '/workspace/robolab', '--entrypoint', 'bash', args.image,
                   '-lc', 'exec "$@"', 'imagined-future-launch', '/workspace/isaaclab/isaaclab.sh',
                   '-p', '/research/scripts/run_cosmos3_robolab_branches.py', '--headless', '--device', 'cuda:0',
                   '--task', task, '--remote-host', 'localhost', '--remote-port', str(args.port),
                   '--recorded-hdf5', f"/recorded_inputs/seed_{protocol['environment_seed']}/{task}/run_0.hdf5",
                   '--output-dir', str(state), '--branch-step', str(branch_step),
                   '--branch-seeds', *map(str, protocol['candidate_seeds']),
                   '--continuation-seeds', *map(str, protocol['continuation_seeds']),
                   '--capability-recipient-seed', str(protocol['recipient_seed']),
                   '--capability-task-id', str(task_id), '--capability-deadline-unix', str(deadline),
                   '--prospective-capability', '--study-id', f'cosmos3-capability-20261219-task{task_id}']
        freeze_json(args.output_dir / f'launch_{task_id}.json', {'task': task, 'started_at_unix': time.time(),
                    'image': args.image, 'task_id': task_id, 'input_state_seed': protocol['environment_seed'],
                    'warp_compatibility_overlay': str(args.warp_package) if args.warp_package else None})
        with (args.output_dir / f'{task}.log').open('w') as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            try:
                return_code = process.wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                subprocess.run(['sudo', 'docker', 'stop', '-t', '10', container], timeout=30, check=False,
                               stdout=subprocess.DEVNULL)
                return_code = process.wait(timeout=30)
        result = {'task': task, 'return_code': return_code, 'summary_written': (state / 'summary.json').exists(),
                  'finished_at_unix': time.time()}
        if result['summary_written']:
            report = json.loads((state / 'summary.json').read_text())
            result['episode_errors'] = sum(row['status'] == 'error' for row in report['episodes'])
        freeze_json(args.output_dir / f'exit_{task_id}.json', result)
        print(json.dumps(result), flush=True)
        if return_code != 0 or not result['summary_written'] or result.get('episode_errors'):
            # Stop systemic simulator/server failures; retain them for diagnosis.
            unhealthy.set()
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        futures = [workers.submit(run_state, index, task, step)
                   for index, (task, step) in enumerate(zip(tasks, branch_steps))]
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: tasks.index(row['task']))
    freeze_json(args.output_dir / 'campaign_finished.json', {'results': results, 'at_unix': time.time(),
                'states_planned': len(tasks), 'states_attempted': sum(row.get('status') != 'skipped' for row in results)})


if __name__ == '__main__':
    main()
