#!/usr/bin/env python3
"""Summarize prospective Cosmos 3 choices using fully paired continuation seeds."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from imagined_future.statistics import cluster_bootstrap_mean


def standalone_generation_cost(label, candidate_count, rows):
    """Account for fresh-cache dependencies in the current research server API."""
    if any('queries' not in row for row in rows):
        return None
    if label == 'native':
        setup = 1
    elif label == 'self_clamp':
        setup = 2  # Native recipient registration, then re-generation with its future.
    elif label.endswith('_transfer'):
        setup = candidate_count + 2  # Candidate pool, native recipient, and clamped generation.
    else:
        setup = candidate_count  # Execute one action from the shared candidate pool.
    return {
        'first_query_generations': setup,
        'mean_total_model_generations': float(np.mean([setup + row['queries'] - 1 for row in rows])),
        'visual_ranking_calls': int(label.startswith(('progress_', 'feasible_'))),
        'scope': 'Derived standalone recipe with an initially empty server registry and the same candidate pool. Not an isolated runtime or FLOP measurement; repeatability audits excluded.',
    }


def ranking_diagnostics(selection, candidate_success, candidate_completion_steps=None):
    """Descriptive within-pool discrimination, never an outcome-based selector."""
    outcomes = np.asarray(candidate_success, dtype=float)
    result = {'candidate_success': outcomes.tolist(), 'random_candidate_success': float(outcomes.mean()),
              'best_observed_candidate_success': float(outcomes.max()),
              'interpretation': 'Post-hoc candidate ceiling is optimistic with finite continuation seeds; it is not an executable selection policy.',
              'scores': {}}
    completion = None if candidate_completion_steps is None else np.asarray(candidate_completion_steps, dtype=float)
    if completion is not None:
        if completion.shape != outcomes.shape or not np.isfinite(completion).all():
            raise ValueError('invalid candidate completion steps')
        result['candidate_restricted_completion_steps'] = completion.tolist()
    for name, score_key in [('progress', 'progress'), ('feasible', 'feasible_progress')]:
        scores = np.asarray(selection['scores'][score_key], dtype=float)
        if scores.shape != outcomes.shape or not np.isfinite(scores).all():
            raise ValueError('invalid frozen ranking scores')
        concordance = []
        for i in range(len(outcomes)):
            for j in range(i + 1, len(outcomes)):
                if outcomes[i] == outcomes[j]:
                    continue
                concordance.append(.5 if scores[i] == scores[j] else float(
                    (scores[i] - scores[j]) * (outcomes[i] - outcomes[j]) > 0))
        selected = selection['choices'][name]
        result['scores'][name] = {
            'values': scores.tolist(), 'score_range': float(np.ptp(scores)),
            'top_tie_count': int(np.sum(scores == scores.max())),
            'outcome_discordant_pairs': len(concordance),
            'pairwise_concordance': float(np.mean(concordance)) if concordance else None,
            'selected_candidate': selected, 'selected_success': float(outcomes[selected]),
            'best_observed_minus_selected': float(outcomes.max() - outcomes[selected]),
        }
        if completion is not None:
            pairs = [(.5 if scores[i] == scores[j] else float(
                (scores[i] - scores[j]) * (completion[j] - completion[i]) > 0))
                for i in range(len(outcomes)) for j in range(i + 1, len(outcomes))
                if completion[i] != completion[j]]
            result['scores'][name].update(
                completion_outcome_discordant_pairs=len(pairs),
                completion_pairwise_concordance=float(np.mean(pairs)) if pairs else None)
    return result


def summarize(root):
    states, errors, excluded_smoke = {}, [], []
    for failure in sorted(root.glob('*/setup_failure.json')):
        errors.append({'state': failure.parent.name, **json.loads(failure.read_text())})
    for protocol_path in sorted(root.glob('*/protocol.json')):
        folder = protocol_path.parent
        protocol = json.loads(protocol_path.read_text())
        if protocol.get('smoke'):
            excluded_smoke.append(folder.name)
            continue
        rows = [json.loads(path.read_text()) for path in folder.glob('task*/summary.json')]
        errors.extend({'state': folder.name, **row} for row in rows if row['status'] == 'error')
        complete = {(row['arm'], row['seed']): row for row in rows if row['status'] == 'complete'}
        state = {'task': protocol['task'], 'environment_seed': protocol['environment_seed'],
                 'coverage': dict(Counter(row['status'] for row in rows)), 'metrics': {}, 'comparisons': {}}
        states[folder.name] = state
        if not (folder / 'selection.json').exists():
            state['ranking_complete'] = False
            continue
        selection = json.loads((folder / 'selection.json').read_text())
        state['choices'] = selection['choices']
        seeds = protocol['continuation_seeds']
        if (folder / 'first_chunks.npz').exists():
            with np.load(folder / 'first_chunks.npz', allow_pickle=False) as payload:
                remaining = list(payload.files)
                groups = []
                while remaining:
                    first = remaining.pop(0)
                    same = [name for name in remaining if np.array_equal(payload[first], payload[name])]
                    remaining = [name for name in remaining if name not in same]
                    if same:
                        groups.append([first, *same])
            state['identical_first_action_groups'] = groups
            state['duplicate_condition_variability'] = {
                'interpretation': 'Identical saved first actions and continuation seeds define repeated conditions. Renderer pixels vary across exact physical restores, so continuations can diverge. These are not independent starting states.',
                'observations': [{
                    'arms': group, 'seed': seed,
                    'successes': [complete[(name, seed)]['success'] for name in group],
                    'policy_steps': [complete[(name, seed)]['policy_steps'] for name in group],
                } for group in groups for seed in seeds if all((name, seed) in complete for name in group)],
            }
        count = len(protocol['candidate_seeds'])
        if (folder / 'first_chunks.npz').exists() and (folder / 'repeat_audit.json').exists():
            with np.load(folder / 'first_chunks.npz', allow_pickle=False) as payload:
                clamp_count = sum(name == 'self_clamp' or name.endswith('_transfer') for name in payload.files)
            state['experiment_generation_accounting'] = {
                'shared_setup': count + 1 + 1 + clamp_count,
                'shared_setup_components': {'candidates': count, 'recipient': 1, 'recipient_repeat_audit': 1,
                                            'clamped_generations': clamp_count},
                'completed_episode_native_continuations': sum(row['queries'] - 1 for row in complete.values())
                    if all('queries' in row for row in complete.values()) else None,
                'scope': 'Successful generations represented by setup artifacts and completed episodes. Shared setup is counted once for the experiment, not once per continuation. Failed or unfinished requests are not included.',
            }
        arms = {'random_candidate': [f'candidate_{i}' for i in range(count)],
                'native': ['native'], 'self_clamp': ['self_clamp'], 'random_transfer': ['random_transfer']}
        for name in ['progress', 'feasible', 'action_medoid']:
            arms[name + '_direct'] = [f"candidate_{selection['choices'][name]}"]
        arms.update({name + '_transfer': [name + '_transfer'] for name in ['progress', 'feasible']})
        for label, names in arms.items():
            expected = [(name, seed) for name in names for seed in seeds]
            if not all(key in complete for key in expected):
                continue
            selected = [complete[key] for key in expected]
            state['metrics'][label] = {'success': float(np.mean([r['success'] for r in selected])),
                'restricted_completion_steps': float(np.mean([
                    r['policy_steps'] if r['success'] else protocol['max_steps'] for r in selected])),
                'mean_executed_action_steps': float(np.mean([r['policy_steps'] for r in selected])),
                'failure_penalty_steps': protocol['max_steps'],
                'episodes': len(selected), 'continuation_seeds': seeds,
                'standalone_generation_cost': standalone_generation_cost(label, count, selected)}
        if 'random_candidate' in state['metrics']:
            outcomes = [np.mean([complete[(f'candidate_{i}', seed)]['success'] for seed in seeds])
                        for i in range(count)]
            completion = [np.mean([complete[(f'candidate_{i}', seed)]['policy_steps']
                                  if complete[(f'candidate_{i}', seed)]['success'] else protocol['max_steps']
                                  for seed in seeds]) for i in range(count)]
            state['ranking_diagnostics'] = ranking_diagnostics(selection, outcomes, completion)
        comparisons = [('self_clamp', 'native')]
        for name in ['progress', 'feasible']:
            comparisons.extend([(name + '_direct', 'random_candidate'), (name + '_direct', 'action_medoid_direct'),
                                (name + '_transfer', 'random_transfer'), (name + '_transfer', name + '_direct'),
                                (name + '_transfer', 'native')])
        for treatment, control in comparisons:
            if treatment not in state['metrics'] or control not in state['metrics']:
                continue
            left, right = state['metrics'][treatment], state['metrics'][control]
            state['comparisons'][treatment + '_minus_' + control] = {
                'success_difference': left['success'] - right['success'],
                'completion_steps_saved': right['restricted_completion_steps'] - left['restricted_completion_steps']}
    aggregate = {}
    for name in sorted({key for state in states.values() for key in state['comparisons']}):
        aggregate[name] = {}
        for measure in ['success_difference', 'completion_steps_saved']:
            values = {unit: state['comparisons'][name][measure] for unit, state in states.items()
                      if name in state['comparisons']}
            aggregate[name][measure] = (cluster_bootstrap_mean(values, seed=20261219) if len(values) > 1 else
                {'units': 1, 'mean': float(next(iter(values.values()))), 'lower': None, 'upper': None,
                 'resamples': 0, 'interval_note': 'No state-level interval from one physical state.'})
    campaign_path = root / 'campaign_protocol.json'
    planned = json.loads(campaign_path.read_text())['tasks_in_order'] if campaign_path.exists() else None
    return {'scope': 'Prospective Cosmos 3 one-time future selection and native closed-loop continuation',
            'inference': 'Descriptive state bootstrap; all prespecified continuation seeds required for each comparison; small samples and multiple comparisons preclude confirmatory claims',
            'completion_cost': 'A success costs its executed action steps; a task failure costs the prespecified max_steps penalty. Environment timeouts can occur earlier than this penalty. Cost differences involving failures are penalty-score differences, not literal executed actions saved. Raw executed steps are reported separately.',
            'controls': 'Random-candidate baseline averages all candidates, not the best observed outcome. Action medoid uses actions only. Direct-selection and transfer are separate comparisons.',
            'computation': 'Standalone costs use current-API dependencies: native=1 initial generation, self clamp=2, selection from K candidates=K, transfer=K+2 (donors, registered native recipient, clamped generation), followed by one generation per continuation query. Random selection is charged the same K-candidate pool; drawing just one random native action is cheaper. VLM ranking and video decoding have additional costs. Shared hardware prevents isolated wall-clock comparisons.',
            'planned_tasks': planned,
            'tasks_without_protocol': [task for task in (planned or []) if task not in states],
            'states': states, 'aggregate': aggregate, 'errors': errors,
            'excluded_smoke_states': excluded_smoke}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    path = args.root / 'analysis.json'
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    print(json.dumps({'states': len(report['states']), 'errors': len(report['errors']), 'aggregate': report['aggregate']}))


if __name__ == '__main__':
    main()
