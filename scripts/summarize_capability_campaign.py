#!/usr/bin/env python3
"""Build an artifact-backed campaign index without pooling different studies."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

from imagined_future.capability import paired_success_difference
from imagined_future.completion_metrics import completion_budget_curves, paired_completion_efficiency


def fully_observed_states(rows, protocol):
    """Require all planned arms AND seeds; errors are recorded but never imputed."""
    expected = set(product(protocol['task_ids'], protocol['initial_states'],
                           protocol['seeds'], protocol['arms']))
    observed = {}
    for row in rows:
        key = (row['task_id'], row['initial_state_index'], row['seed'], row['arm'])
        if key not in expected or key in observed:
            raise ValueError(f'unexpected or duplicate trial: {key}')
        observed[key] = row
    eligible, coverage = [], {}
    for task, state in product(protocol['task_ids'], protocol['initial_states']):
        keys = [(task, state, seed, arm) for seed, arm in product(protocol['seeds'], protocol['arms'])]
        complete = [key for key in keys if key in observed and observed[key]['status'] == 'complete']
        coverage[f'task{task}_init{state}'] = {
            'planned': len(keys), 'observed': sum(key in observed for key in keys), 'complete': len(complete),
            'fully_observed': len(complete) == len(keys),
        }
        if len(complete) == len(keys):
            eligible.extend(observed[key] for key in keys)
    return eligible, coverage, len(expected)


def completed_seed_prefix(rows, protocol):
    """Retain only consecutive planned seed blocks complete for every state/arm."""
    fully_observed_states(rows, protocol)  # Reject duplicate or unplanned records.
    observed = {(r['task_id'], r['initial_state_index'], r['seed'], r['arm']): r for r in rows}
    included = []
    for seed in protocol['seeds']:
        keys = [(task, state, seed, arm) for task, state, arm in
                product(protocol['task_ids'], protocol['initial_states'], protocol['arms'])]
        if not all(key in observed and observed[key]['status'] == 'complete' for key in keys):
            break
        included.append(seed)
    return [row for row in rows if row['seed'] in included], included


def classify_errors(rows):
    errors = [row for row in rows if row['status'] == 'error']
    budget = sum(row.get('error_type') == 'TimeoutError'
                 and row.get('error') == 'campaign deadline reached mid-episode' for row in errors)
    return {'administrative_budget_interruptions': budget, 'other_runtime_errors': len(errors) - budget,
            'scope': 'Both remain unknown task outcomes; the original error records are unchanged.'}


def comparison_estimates(rows, comparisons, protocol):
    return [{
        'success': paired_success_difference(rows, treatment, control),
        'physical_steps_and_inference': paired_completion_efficiency(rows, treatment, control,
                                                                    budget=protocol['max_policy_steps']),
    } for treatment, control in comparisons if treatment in protocol['arms'] and control in protocol['arms']]


class ArtifactReader:
    def __init__(self, root):
        self.root, self.hashes = root, {}

    def read(self, relative, *, optional=False):
        path = self.root / relative
        if optional and not path.exists():
            return None
        content = path.read_bytes()
        self.hashes[str(relative)] = hashlib.sha256(content).hexdigest()
        return json.loads(content)


def policy_stage(reader, relative, comparisons, *, describe_seed_prefix=False):
    protocol = reader.read(relative / 'protocol.json', optional=True)
    if protocol is None:
        return {'status': 'not_started'}
    rows = [reader.read(path.relative_to(reader.root))
            for path in sorted((reader.root / relative).glob('*/summary.json'))
            if '.interrupted_' not in path.parent.name]
    matched, coverage, planned = fully_observed_states(rows, protocol)
    by_arm = {}
    for arm in protocol['arms']:
        records = [row for row in rows if row['arm'] == arm]
        completed = [row for row in records if row['status'] == 'complete']
        by_arm[arm] = {
            'statuses': dict(Counter(row['status'] for row in records)),
            'successes': sum(bool(row['success']) for row in completed),
            'task_failures': sum(not row['success'] for row in completed),
        }
    curves = completion_budget_curves(matched, protocol['arms'], budget=protocol['max_policy_steps'])
    matched_metrics = {arm: {
        'success': values['success_at_budget'][-1] if values['success_at_budget'] else None,
        'restricted_completion_steps': values['restricted_mean_completion_steps'],
        'inference_calls': values['mean_inference_calls'],
    } for arm, values in curves['arms'].items()}
    audit = reader.read(relative / 'integrity_audit.json', optional=True)
    prefix_summary = None
    if describe_seed_prefix:
        prefix_rows, included = completed_seed_prefix(rows, protocol)
        prefix_summary = {
            'scope': 'Post-hoc descriptive coverage analysis, not the prespecified full-seed primary analysis. Include only the consecutive prefix of planned seeds completed for every enrolled state and every arm; task failures stay included. Stop at the first incomplete/error-containing block, regardless of later outcomes. No new significance claim.',
            'planned_seeds': protocol['seeds'], 'included_seeds': included,
            'excluded_seeds': protocol['seeds'][len(included):],
            'records': len(prefix_rows),
            'counts_by_arm': {arm: {
                'completed': sum(row['arm'] == arm for row in prefix_rows),
                'successes': sum(row['arm'] == arm and row['success'] for row in prefix_rows),
                'task_failures': sum(row['arm'] == arm and not row['success'] for row in prefix_rows),
            } for arm in protocol['arms']},
            'comparisons': comparison_estimates(prefix_rows, comparisons, protocol) if included else [],
        }
    return {
        'planned': planned, 'terminal_records': len(rows), 'without_terminal_record': planned - len(rows),
        'completed': sum(row['status'] == 'complete' for row in rows),
        'runtime_errors': sum(row['status'] == 'error' for row in rows),
        'error_classification': classify_errors(rows),
        'task_coverage': coverage, 'all_observed_counts_by_arm': by_arm,
        'all_observed_counts_scope': 'Raw coverage counts have unequal exposure while running; compare paired estimates below.',
        'complete_state_scope': 'Sensitivity summary requiring all prespecified arms and seeds within each physical state; stricter than available-seed summaries in individual run analyses.',
        'fully_observed_states': curves['paired_states'], 'fully_observed_state_seed_units': curves['paired_episodes'],
        'complete_state_metrics': matched_metrics,
        'complete_state_comparisons': comparison_estimates(matched, comparisons, protocol),
        'descriptive_completed_seed_prefix': prefix_summary,
        'artifact_audit': None if audit is None else {
            'passed': audit['passed'], 'errors': audit['errors'], 'warnings': audit['warnings'],
            'scope': audit['scope'], 'source': str(relative / 'integrity_audit.json'),
        },
    }


def summarize(root):
    reader = ArtifactReader(root)
    validation = reader.read(Path('campaign_v1/validation_selection.json'), optional=True)
    campaign = reader.read(Path('campaign_v1/campaign_protocol.json'))
    comparisons = []
    if validation:
        for chosen in validation['chosen']:
            for control in dict.fromkeys(['native', 'random4', *campaign['controls'][chosen['family']]]):
                if chosen['arm'] != control:
                    comparisons.append((chosen['arm'], control))
    stages = {}
    for name, relative, stage_comparisons in [
        ('policy_pilot', 'campaign_v1/pilot', []),
        ('policy_validation', 'campaign_v1/validation', comparisons),
        ('pathway_discovery', 'mediation_v2/rollouts', []),
        ('pathway_replication', 'pathway_replication_v1/rollouts', []),
        ('self_refinement', 'self_refinement_v1/rollouts', []),
    ]:
        if name == 'pathway_replication':
            replication = reader.read(Path('pathway_replication_v1/replication_protocol.json'), optional=True)
            stage_comparisons = replication['primary_cost_comparisons'] if replication else []
        if name == 'self_refinement':
            refinement = reader.read(Path('self_refinement_v1/refinement_protocol.json'), optional=True)
            stage_comparisons = (refinement['primary_success_comparisons'] + refinement['secondary_modality_comparisons']) if refinement else []
        stages[name] = policy_stage(reader, Path(relative), stage_comparisons)
    for name, relative, terminal in [
        ('pathway_discovery', 'mediation_v2', 'mediation_results.json'),
        ('pathway_replication', 'pathway_replication_v1', 'replication_results.json'),
    ]:
        stages[name]['controller_result'] = reader.read(Path(relative) / terminal, optional=True)
        stages[name]['pathway_analysis'] = reader.read(Path(relative) / 'secondary_analysis.json', optional=True)
    stages['policy_validation']['controller_result'] = reader.read(Path('campaign_v1/campaign_finished.json'), optional=True)
    stages['policy_validation']['frozen_family_selection'] = validation
    stages['self_refinement']['controller_result'] = reader.read(Path('self_refinement_v1/refinement_results.json'), optional=True)
    stages['self_refinement']['followup_protocol'] = reader.read(Path('self_refinement_v1/refinement_protocol.json'), optional=True)
    recovery = reader.read(Path('failure_recovery_v1/recovery_protocol.json'), optional=True)
    recovery_result = reader.read(Path('failure_recovery_v1/recovery_results.json'), optional=True)
    for cohort in ['validation_states', 'replication_states']:
        design = recovery['design'] if recovery else {}
        recovery_comparisons = design.get('primary_success_comparisons', []) + design.get('secondary_modality_comparisons', [])
        stage = policy_stage(reader, Path('failure_recovery_v1') / cohort, recovery_comparisons,
                             describe_seed_prefix=True)
        stage['population_scope'] = 'Exploratory recovery in states selected solely for prior native failures; fresh seeds, previously observed physical states. Not general-state performance.'
        stage['enrollment'] = recovery['cohorts'][cohort] if recovery else None
        stage['controller_result'] = recovery_result
        stages['failure_recovery_' + cohort] = stage
    c3 = reader.read(Path('cosmos3_capability_v2/analysis.json'), optional=True)
    if c3:
        protocol = reader.read(Path('cosmos3_capability_v2/campaign_protocol.json'))
        planned = len(protocol['tasks_in_order']) * len(protocol['continuation_seeds']) * (len(protocol['candidate_seeds']) + 5)
        statuses = Counter()
        for state in c3['states'].values():
            statuses.update(state['coverage'])
        stages['cosmos3'] = {
            'planned': planned, 'terminal_records': sum(statuses.values()), 'statuses': dict(statuses),
            'without_terminal_record': planned - sum(statuses.values()),
            'controller_result': reader.read(Path('cosmos3_capability_v2/campaign_finished.json'), optional=True),
            'analysis': c3,
            'artifact_audit': reader.read(Path('cosmos3_capability_v2/integrity_audit.json'), optional=True),
        }
    archive = reader.read(Path('archive_calibration_v1/calibration_results.json'), optional=True)
    provenance_paths = [
        'verification/frozen_source_recovery.json', 'verification/dependency_source_audit.json',
        'verification/simulator_source_audit.json', 'verification/dependency_repositories.json',
        'campaign_v1/runtime_environment_full.json', 'cosmos3_readiness/model_provenance.json',
        'cosmos3_readiness/warp_compatibility.json',
    ]
    provenance = {name: value for name in provenance_paths
                  if (value := reader.read(Path(name), optional=True)) is not None}
    return {
        'scope': 'Separate prospective capability studies, exploratory pilot/discovery, and retrospective archive analysis. No pooling across models or study populations.',
        'public_artifacts': 'https://huggingface.co/datasets/nicolesplaining/imagined-future-capability-20261219',
        'interpretation_constraints': [
            'Task success, physical completion cost, and model inference cost are different outcomes.',
            'Zero success contrasts at an observed ceiling do not establish equivalence or noninferiority.',
            'Selection must outperform random candidate choice; future transfer must also be compared with directly executing the selected action and self clamping.',
            'A pathway interaction can connect an intervention to behavior without establishing semantic consequence reasoning or a planning computation.',
            'Small state counts and multiple comparisons make bootstrap intervals descriptive.',
            'Cosmos 3 has exact physical restores but rendering variation; repeated identical first actions need not yield identical continuations.',
            'Learned values are discounted-return predictions, not calibrated task-success probabilities.',
            'Pilot family selection and post-hoc discovery costs require separate fresh validation; incomplete observations are never silently counted as task failures.',
        ],
        'studies': stages,
        'artifact_finalization': reader.read(Path('verification/artifact_finalization.json'), optional=True),
        'reproducibility': {
            'scope': 'Frozen research-source recovery, dependency revisions, exact archived exceptions, and runtime package inventories.',
            'artifact_paths': list(provenance),
            'research_source_versions_publicly_recoverable': provenance.get(
                'verification/frozen_source_recovery.json', {}).get('all_sources_publicly_recoverable'),
        },
        'retrospective_archive': None if archive is None else {key: value for key, value in archive.items() if key != 'rows'},
        'excluded_readiness_and_superseded_runs': [
            'smoke_v1', 'smoke_v2', 'mediation_smoke_v1', 'mediation_v1',
            'cosmos3_smoke_rtx_v1', 'cosmos3_smoke_rtx_v2', 'cosmos3_smoke_rtx_v3',
            'cosmos3_smoke_rtx_v4', 'cosmos3_parallel_smoke_v1', 'cosmos3_capability_v1',
        ],
        'source_sha256': reader.hashes,
        'reporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    output = args.root / 'campaign_results.json'
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    print(json.dumps({name: {key: value for key, value in study.items()
                             if key in ['planned', 'terminal_records', 'completed', 'runtime_errors', 'fully_observed_states']}
                      for name, study in report['studies'].items()}))


if __name__ == '__main__':
    main()
