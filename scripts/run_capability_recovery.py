#!/usr/bin/env python3
"""Execute a frozen, conditional native-failure recovery study on fresh seeds."""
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
from imagined_future.capability_recovery import cohort_time_budget, enroll_native_failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--validation-terminal', type=Path, required=True)
    parser.add_argument('--lock-file', type=Path, required=True)
    args = parser.parse_args()
    lock = args.lock_file.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    design_bytes = args.design.read_bytes()
    design = json.loads(design_bytes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    terminal_paths = {
        'validation_states': args.validation_terminal,
        'replication_states': args.source_root / 'pathway_replication_v1/replication_results.json',
    }
    # Both terminal records must exist before any enrollment or model generation.
    terminals = {name: {'record': json.loads(path.read_bytes()),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                 for name, path in terminal_paths.items()}
    cohorts, seen = {}, set()
    for name in design['cohort_order']:
        root = args.source_root / design['source_cohorts'][name]
        enrollment = enroll_native_failures(root, fresh_seeds=design['seeds'])
        protocol = enrollment['source_protocol']
        if protocol['suite'] != design['suite'] or protocol['max_policy_steps'] != design['max_policy_steps']:
            raise ValueError('source environment differs from frozen design')
        if len(protocol['initial_states']) != 1:
            raise ValueError('each source cohort must have one initial state index')
        for state in enrollment['enrolled_states']:
            key = (state['task_id'], state['initial_state_index'])
            if key in seen:
                raise ValueError('duplicate physical state across source cohorts')
            seen.add(key)
        # Preserve the original bytes as well as their parsed enrollment evidence.
        sources = ['protocol.json', *[item['path'] for item in enrollment['native_evidence']]]
        for relative in sources:
            evidence_name = 'source_protocol.json' if relative == 'protocol.json' else Path(relative).parent.name + '.json'
            target = args.output_dir / 'enrollment_evidence' / name / evidence_name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write((root / relative).read_bytes())
        enrollment['planned_trials'] = len(enrollment['enrolled_states']) * len(design['seeds']) * len(design['arms'])
        cohorts[name] = enrollment
    started = time.time()
    deadline = min(started + design['maximum_hours'] * 3600,
                   design['deadline_unix'] - design['resource_reserve_seconds'])
    freeze_json(args.output_dir / 'recovery_protocol.json', {
        'design': design, 'design_sha256': hashlib.sha256(design_bytes).hexdigest(),
        'source_terminal_records': terminals, 'cohorts': cohorts,
        'arms': arm_manifest(design['arms']), 'enrollment_frozen_at_unix': started,
        'generation_deadline_unix': deadline,
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    results = {}
    names = design['cohort_order']
    scripts = Path(__file__).resolve().parent
    for index, name in enumerate(names):
        cohort = cohorts[name]
        planned = cohort['planned_trials']
        remaining_trials = sum(cohorts[n]['planned_trials'] for n in names[index:])
        budget = cohort_time_budget(now=time.time(), deadline=deadline, trials=planned,
                                    remaining_trials=remaining_trials)
        if not planned or budget < 60:
            results[name] = {'status': 'skipped', 'planned_trials': planned,
                             'reason': 'no native-failure states' if not planned else 'insufficient remaining time'}
            continue
        tasks = [state['task_id'] for state in cohort['enrolled_states']]
        initial_state = cohort['source_protocol']['initial_states'][0]
        command = [sys.executable, '-u', str(scripts / 'run_capability_study.py'),
                   '--output-dir', str(args.output_dir / name), '--suite', design['suite'],
                   '--max-hours', str((budget - 30) / 3600),
                   '--max-policy-steps', str(design['max_policy_steps']),
                   '--task-ids', *map(str, tasks), '--initial-states', str(initial_state),
                   '--seeds', *map(str, design['seeds']), '--arms', *design['arms']]
        freeze_json(args.output_dir / f'{name}_launch.json', {
            'command': command, 'allocated_seconds': budget, 'started_at_unix': time.time()})
        print('RECOVERY_START ' + json.dumps(command), flush=True)
        with (args.output_dir / f'{name}.log').open('x') as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = -signal.SIGTERM
        rows = [json.loads(path.read_text()) for path in (args.output_dir / name).glob('*/summary.json')
                if '.interrupted_' not in path.parent.name]
        results[name] = {
            'status': 'finished', 'return_code': code, 'planned_trials': planned,
            'terminal_records': len(rows), 'completed': sum(row['status'] == 'complete' for row in rows),
            'runtime_errors': sum(row['status'] == 'error' for row in rows),
            'without_terminal_record': planned - len(rows), 'finished_at_unix': time.time(),
        }
        freeze_json(args.output_dir / f'{name}_results.json', results[name])
    freeze_json(args.output_dir / 'recovery_results.json', {
        'scope': design['scope'], 'cohorts': results, 'finished_at_unix': time.time(),
        'planned_trials': sum(c['planned_trials'] for c in cohorts.values()),
    })


if __name__ == '__main__':
    main()
