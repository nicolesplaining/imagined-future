#!/usr/bin/env python3
"""Run a frozen Cosmos 3 capability protocol with an isolated RoboLab container."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

from imagined_future.capability import freeze_json


def validate_adoption(details, *, task, output_dir, code_root, image):
    """Never adopt an unrelated container or relaunch an interrupted state."""
    command = details['Config']['Cmd']
    expected_state = str(output_dir.resolve() / task)
    for flag, value in [('--task', task), ('--output-dir', expected_state)]:
        if flag not in command or command[command.index(flag) + 1] != value:
            raise ValueError(f'container does not match {flag}')
    if details['Config']['Image'] != image:
        raise ValueError('container image differs')
    mounts = {item['Destination']: item['Source'] for item in details['Mounts']}
    if mounts.get('/research') != str(code_root.resolve()) or mounts.get(str(output_dir.resolve())) != str(output_dir.resolve()):
        raise ValueError('container research/output mounts differ')
    if not details['State']['Running']:
        raise ValueError('only a live container can be adopted')
    return details['Id']


def terminal_result(state, task, return_code):
    result = {'task': task, 'return_code': return_code, 'summary_written': (state / 'summary.json').exists(),
              'finished_at_unix': time.time()}
    if result['summary_written']:
        report = json.loads((state / 'summary.json').read_text())
        if report['task'] != task:
            raise ValueError('state summary task differs')
        result['episode_errors'] = sum(row['status'] == 'error' for row in report['episodes'])
        result['incomplete'] = len(report['episodes']) != report['expected_episodes']
    return result


def wait_adopted_container(container_id, deadline):
    observation_errors = []
    while time.time() < deadline:
        try:
            waited = subprocess.run(['sudo', 'docker', 'wait', container_id], capture_output=True, text=True,
                                    timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            break  # The wait is bounded by the actual campaign deadline.
        if waited.returncode == 0:
            return int(waited.stdout.strip()), observation_errors
        observation_errors.append(waited.stderr[-1000:])
        inspection = subprocess.run(['sudo', 'docker', 'inspect', container_id], capture_output=True,
                                    text=True, timeout=20)
        if inspection.returncode == 0:
            state = json.loads(inspection.stdout)[0]['State']
            if not state['Running']:
                return int(state['ExitCode']), observation_errors
        elif 'No such object' in inspection.stderr or 'No such container' in inspection.stderr:
            # Auto-removed container: its saved scientific summary is checked separately.
            return None, observation_errors
        time.sleep(2)  # A client observation failure is not a terminal simulator state.
    subprocess.run(['sudo', 'docker', 'stop', '-t', '10', container_id], timeout=30, check=False,
                   stdout=subprocess.DEVNULL)
    return None, [*observation_errors, 'campaign deadline interrupted the adopted process']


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
    parser.add_argument('--resume', action='store_true',
                        help='Reuse terminal states and adopt validated live containers; never restart an interrupted state.')
    parser.add_argument('--isolate-workers', action='store_true',
                        help='Use private IPC and a separate Kit cache per task.')
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    coordinator_lock = (args.output_dir / '.coordinator.lock').open('a')
    fcntl.flock(coordinator_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.workers > 1 and not args.isolate_workers:
        parser.error('parallel simulators require --isolate-workers')
    if (args.output_dir / 'campaign_finished.json').exists():
        raise FileExistsError('campaign already has a terminal record')
    protocol = json.loads((args.output_dir / 'campaign_protocol.json').read_text())
    deadline = float(protocol['deadline_unix'])
    tasks, branch_steps = protocol['tasks_in_order'], protocol['branch_steps']
    if len(tasks) != len(branch_steps) or len(set(tasks)) != len(tasks):
        raise ValueError('invalid fixed task plan')
    for task in tasks:
        path = args.recorded_root / f"seed_{protocol['environment_seed']}" / task
        if not all((path / name).is_file() for name in ['run_0.hdf5', 'env_cfg.json']):
            raise FileNotFoundError(f'missing recorded input for {task}')
        if (args.output_dir / task).exists() and not args.resume:
            raise FileExistsError(f'refusing to mix process blocks in existing state directory: {task}')
    resources_name = f'execution_resources_resume_{time.time_ns()}.json' if args.resume else 'execution_resources.json'
    freeze_json(args.output_dir / resources_name, {
        'simulator_workers': args.workers, 'shared_simulator_gpu': args.workers > 1,
        'isolated_new_worker_caches_and_ipc': args.isolate_workers,
        'resume_without_restarting_trials': args.resume,
        'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'ordering': 'fixed task queue; next task starts when a worker is available, independent of outcome',
        'deadline_unix': deadline, 'created_at_unix': time.time(),
    })
    results = []
    unhealthy = threading.Event()

    def record_result(task_id, result):
        freeze_json(args.output_dir / f'exit_{task_id}.json', result)
        print(json.dumps(result), flush=True)
        if result['return_code'] not in (0, None) or not result['summary_written'] or result.get('episode_errors') or result.get('incomplete'):
            unhealthy.set()
        return result

    def run_state(task_id, task, branch_step):
        state = args.output_dir / task
        container = f'imagined-cosmos3-capability-{task_id}'
        if args.resume:
            exit_path = args.output_dir / f'exit_{task_id}.json'
            if exit_path.exists():
                result = json.loads(exit_path.read_text())
                if result.get('return_code') != 0 or not result.get('summary_written') or result.get('episode_errors') or result.get('incomplete'):
                    unhealthy.set()
                elif not (state / 'summary.json').exists():
                    raise ValueError('terminal record exists without its state summary')
                return result
            inspection = subprocess.run(['sudo', 'docker', 'inspect', container], capture_output=True, text=True, timeout=20)
            if inspection.returncode == 0:
                details = json.loads(inspection.stdout)[0]
                container_id = validate_adoption(details, task=task, output_dir=args.output_dir,
                                                 code_root=args.code_root, image=args.image)
                freeze_json(args.output_dir / f'adoption_{task_id}_{time.time_ns()}.json', {
                    'task': task, 'container_id': container_id, 'adopted_at_unix': time.time(),
                    'scope': 'Existing process continues without regeneration or state replacement',
                })
                return_code, observation_errors = wait_adopted_container(container_id, deadline)
                result = terminal_result(state, task, return_code)
                if observation_errors:
                    result['process_observation_errors'] = observation_errors
                return record_result(task_id, result)
            if (state / 'summary.json').exists():
                result = terminal_result(state, task, None)
                result['process_observation_note'] = 'Container already removed; terminal scientific summary retained; exit status unavailable.'
                return record_result(task_id, result)
            if state.exists() or (args.output_dir / f'launch_{task_id}.json').exists():
                raise RuntimeError(f'{task}: interrupted process block cannot be restarted; preserve its artifacts')
        if time.time() >= deadline - 180 or unhealthy.is_set():
            result = {'task': task, 'status': 'skipped', 'reason': 'deadline or previous runtime failure'}
            freeze_json(args.output_dir / f'exit_{task_id}.json', result)
            return result
        if state.exists():
            raise FileExistsError(f'refusing to mix process blocks in existing state directory: {state}')
        runtime_mounts = []
        if args.warp_package:
            if not (args.warp_package / '__init__.py').is_file():
                raise FileNotFoundError('missing complete Warp compatibility package')
            runtime_mounts.extend(['-v', str(args.warp_package.resolve()) +
                                   ':/isaac-sim/extscache/omni.warp.core-1.7.1+lx64/warp:ro'])
        if args.kit_cache:
            cache = args.kit_cache / f'task_{task_id}' if args.isolate_workers else args.kit_cache
            cache.mkdir(parents=True, exist_ok=True)
            runtime_mounts.extend(['-v', str(cache.resolve()) + ':/isaac-sim/kit/cache'])
        ipc = ['--ipc', 'private', '--shm-size', '4g'] if args.isolate_workers else ['--ipc', 'host']
        command = ['sudo', 'docker', 'run', '--rm', '--name', container, '--runtime=nvidia',
                   '--gpus', 'all', '--network', 'host', *ipc,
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
        return record_result(task_id, terminal_result(state, task, return_code))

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
