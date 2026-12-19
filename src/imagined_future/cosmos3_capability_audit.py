"""Check prospective Cosmos 3 artifacts without regenerating model outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def audit_state(root: Path):
    root = Path(root)
    issues, warnings, episodes = [], [], []
    report = {'state': root.name, 'issues': issues, 'warnings': warnings, 'episodes': episodes}

    def read(name):
        return json.loads((root / name).read_text())

    required = ['protocol.json', 'selection.json', 'execution_plan.json', 'repeat_audit.json',
                'candidate_metadata.json', 'intervention_metadata.json', 'first_chunks.npz']
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        if (root / 'summary.json').exists():
            return dict(report, status='invalid_artifact', missing=missing, passed=False,
                        issues=['finished state is missing required artifacts'])
        return dict(report, status='awaiting_setup', missing=missing, passed=None)
    protocol, selection, plan = read('protocol.json'), read('selection.json'), read('execution_plan.json')
    digest = hashlib.sha256((root / 'selection.json').read_bytes()).hexdigest()
    if digest != plan['selection_sha256']:
        issues.append('execution plan selection hash differs from frozen selection')
    repeat = read('repeat_audit.json')
    if repeat['action_maximum_absolute_error'] != 0 or not all(
            repeat[key] for key in ['same_future_hash', 'same_state_hash']):
        issues.append('fixed-state native repeat was not exact')
    restore = protocol['restore_audit']
    if restore['prefix_maximum_state_error'] != 0 or len(set(restore['state_digests'])) != 1:
        issues.append('physical state replay was not exact')
    report['restore_image_maximum_absolute_errors'] = restore['image_maximum_absolute_errors']
    if any(restore['image_maximum_absolute_errors']):
        warnings.append('renderer pixels vary across exact physical restores; candidate generation uses one frozen observation')
    metadata = read('candidate_metadata.json')
    if len(metadata) != len(protocol['candidate_seeds']) + 1:
        issues.append('candidate metadata count differs from protocol')
    if {item['research_state_hash'] for item in metadata} != {selection['state_hash']}:
        issues.append('candidate input state hashes differ')
    intervention = read('intervention_metadata.json')
    for arm in ['self_clamp', 'progress_transfer', 'feasible_transfer', 'random_transfer']:
        if any(intervention[arm][key] != 0 for key in [
                'research_maximum_action_input_error', 'research_maximum_action_output_error']):
            issues.append(f'{arm}: future clamp changed action coordinates directly')
    report['self_clamp_action_max_error'] = intervention['self_clamp_action_max_error']
    planned = {tuple(job) for job in plan['jobs']}
    if len(planned) != len(plan['jobs']):
        issues.append('duplicate jobs in execution plan')
    seen = set()
    with np.load(root / 'first_chunks.npz', allow_pickle=False) as first:
        for key in first.files:
            if not np.isfinite(first[key]).all():
                issues.append(f'{key}: nonfinite first action')
        for summary_path in sorted(root.glob('task*/summary.json')):
            row = json.loads(summary_path.read_text())
            folder, label = summary_path.parent, summary_path.parent.name
            key = (row['arm'], row['seed'])
            if key not in planned or key in seen:
                issues.append(f'{label}: unplanned or duplicate episode')
            seen.add(key)
            if row['selection_sha256'] != digest:
                issues.append(f'{label}: summary selection hash differs')
            episodes.append({'episode': label, 'status': row['status']})
            if row['status'] not in ['complete', 'smoke']:
                continue
            if (row['status'] == 'smoke') != protocol['smoke']:
                issues.append(f'{label}: smoke label disagrees with protocol')
            queries = sorted(folder.glob('query_*'))
            if len(queries) != row['queries']:
                issues.append(f'{label}: query count differs')
            steps = 0
            for index, query in enumerate(queries):
                query_selection = json.loads((query / 'selection.json').read_text())
                execution = json.loads((query / 'execution.json').read_text())
                if query_selection['selection_sha256'] != digest:
                    issues.append(f'{label}/{query.name}: selection hash differs')
                if not selection['frozen_at_unix'] <= query_selection['chosen_at_unix'] <= execution['started_at_unix']:
                    issues.append(f'{label}/{query.name}: selection was not frozen before execution')
                with np.load(query / 'predictions.npz', allow_pickle=False) as data:
                    if not np.isfinite(data['action']).all():
                        issues.append(f'{label}/{query.name}: nonfinite predicted action')
                    if index == 0 and not np.array_equal(data['action'], first[row['arm']]):
                        issues.append(f'{label}: first predicted action differs from frozen arm')
                with np.load(query / 'execution.npz', allow_pickle=False) as data:
                    count = len(data['actions'])
                    if count != execution['steps'] or execution['total_steps'] != steps + count:
                        issues.append(f'{label}/{query.name}: action count differs')
                    if not np.isfinite(data['actions']).all():
                        issues.append(f'{label}/{query.name}: nonfinite executed action')
                    if 'frame_steps' in data:
                        times = data['frame_steps']
                        if len(times) != len(data['frames']) or np.any(np.diff(times) <= 0) or np.any(times <= steps) or np.any(times > steps + count):
                            issues.append(f'{label}/{query.name}: invalid frame timestamps')
                    elif len(data['frames']):
                        warnings.append(f'{label}/{query.name}: historical artifact without explicit frame timestamps')
                    steps += count
            if steps != row['policy_steps']:
                issues.append(f'{label}: execution length differs from summary')
            if queries and (execution['success'] != row['success'] or execution['truncated'] != row['truncated']):
                issues.append(f'{label}: terminal outcome differs from summary')
    report.update(status='audited', passed=not issues, planned_episodes=len(planned),
                  terminal_episodes=len(seen), pending_episodes=len(planned - seen),
                  smoke=protocol['smoke'])
    return report


def audit_campaign(root):
    reports = []
    for protocol in sorted(Path(root).glob('*/protocol.json')):
        try:
            reports.append(audit_state(protocol.parent))
        except (KeyError, ValueError, OSError) as error:
            reports.append({'state': protocol.parent.name, 'passed': False, 'status': 'invalid_artifact',
                            'issues': [f'{type(error).__name__}: {error}']})
    return {'scope': 'Artifact integrity only; not semantic validity or evidence of capability gain',
            'passed': all(row['passed'] is not False for row in reports), 'states': reports}
