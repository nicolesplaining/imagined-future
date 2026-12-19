"""Preserve interrupted rollout payloads after verified writers stop and final sync."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time


EPISODE = re.compile(r"task(?P<task>\d+)_init(?P<initial>\d+)_seed(?P<seed>\d+)_(?P<arm>.+?)(?:\.interrupted_\d+)?$")


def record_interrupted_episodes(source_root: Path, stop_evidence: Path) -> dict:
    """The caller supplies actual process/container observations, then a fresh sync.

    Never infer that writers stopped from an old PID file, a deadline, or a missing
    summary. Preserve unknown outcomes and do not create scientific summaries.
    """
    source_root = source_root.resolve()
    evidence_relative = stop_evidence.resolve().relative_to(source_root)
    raw = stop_evidence.read_bytes()
    evidence = json.loads(raw)
    observations = evidence.get('observations', [])
    if not observations or any(
        row.get('return_code') != 0 or row.get('live_trial_writers') != []
        or row.get('running_trial_containers') != [] or not row.get('observed_at_unix')
        for row in observations
    ):
        raise ValueError('all trial writers must be observed stopped on every source host')
    codes = evidence.get('rsync_return_codes')
    if (not isinstance(codes, list) or not codes or any(code != 0 for code in codes)
            or evidence.get('synchronized_at_unix', 0) < max(row['observed_at_unix'] for row in observations)):
        raise ValueError('a successful cache synchronization after stopping writers is required')
    evidence_hash = hashlib.sha256(raw).hexdigest()
    interrupted, existing_terminal = [], 0
    for folder in sorted(source_root.rglob('task*_init*_seed*_*')):
        if not folder.is_dir() or folder.is_symlink():
            continue
        match = EPISODE.fullmatch(folder.name)
        if not match or any(part.startswith('.') for part in folder.relative_to(source_root).parts):
            continue
        summary_path = folder / 'summary.json'
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_bytes())
            except (json.JSONDecodeError, UnicodeDecodeError):
                summary = {}
            if (isinstance(summary, dict) and summary.get('status') in {'complete', 'smoke', 'error'}
                    and {'arm', 'task_id', 'initial_state_index', 'seed'} <= set(summary)):
                existing_terminal += 1
                continue
        marker = folder / 'interruption.json'
        if not marker.exists():
            executions, invalid_json = [], []
            for path in sorted(folder.rglob('*.json')):
                try:
                    value = json.loads(path.read_bytes())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    invalid_json.append(str(path.relative_to(folder)))
                    continue
                if path.name == 'execution.json' and isinstance(value, dict):
                    executions.append(value)
            record = {
                'record_origin': 'artifact_finalizer', 'status': 'interrupted', 'success': None,
                'task_id': int(match['task']), 'initial_state_index': int(match['initial']),
                'seed': int(match['seed']), 'arm': match['arm'],
                'termination_verified': True,
                'writer_stop_evidence': str(evidence_relative),
                'writer_stop_evidence_sha256': evidence_hash,
                'recorded_at_unix': time.time(),
                'recorded_execution_queries': len(executions),
                'policy_steps_lower_bound': sum(int(row.get('executed_steps', row.get('steps', 0))) for row in executions),
                'invalid_json_preserved': invalid_json,
                'outcome_rule': 'No valid terminal scientific summary exists. The outcome is unknown and excluded from success or failure estimates; saved payloads may be partial. Recorded steps are a lower bound, not an episode completion cost.',
            }
            temporary = marker.with_suffix('.partial')
            temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
            temporary.replace(marker)
        interrupted.append(str(folder.relative_to(source_root)))
    return {
        'scope': 'Artifact preservation after actual writer-stop observations and a subsequent successful synchronization. Original summaries and outcomes are unchanged.',
        'stop_evidence': str(evidence_relative), 'stop_evidence_sha256': evidence_hash,
        'existing_terminal_episodes': existing_terminal, 'interrupted_episodes': interrupted,
        'interrupted_count': len(interrupted), 'recorded_at_unix': time.time(),
    }
