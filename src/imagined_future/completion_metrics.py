"""Failure-penalized physical completion cost and matched budget curves."""

from collections import defaultdict

import numpy as np


def restricted_completion_steps(row, *, budget):
    if budget <= 0 or row.get("status") != "complete":
        raise ValueError("a positive budget and a completed trajectory are required")
    steps = int(row["policy_steps"])
    if steps < 0:
        raise ValueError("action steps must be nonnegative")
    return min(steps, budget) if row["success"] else budget


def completed_table(rows, arms):
    table = defaultdict(dict)
    for row in rows:
        if row.get("status") != "complete" or row["arm"] not in arms:
            continue
        key = (int(row["task_id"]), int(row["initial_state_index"]), int(row["seed"]))
        if row["arm"] in table[key]:
            raise ValueError("duplicate completed trajectory")
        table[key][row["arm"]] = row
    return {key: entries for key, entries in table.items() if set(entries) == set(arms)}


def paired_completion_efficiency(rows, treatment, control, *, budget=520, seed=1901, bootstrap_replicates=10000):
    if treatment == control:
        raise ValueError("treatment and control must differ")
    table = completed_table(rows, {treatment, control})
    states = defaultdict(list)
    calls = defaultdict(list)
    for key, entries in table.items():
        states[key[:2]].append(restricted_completion_steps(entries[control], budget=budget)
                               - restricted_completion_steps(entries[treatment], budget=budget))
        calls[key[:2]].append(entries[treatment]["inference_calls"] - entries[control]["inference_calls"])
    values = np.array([np.mean(v) for v in states.values()])
    interval = None
    if len(values) > 1:
        draws = np.random.default_rng(seed).choice(values, size=(bootstrap_replicates, len(values))).mean(1)
        interval = np.quantile(draws, [.025, .975]).tolist()
    return {
        "treatment": treatment, "control": control, "budget": budget,
        "scope": "positive physical steps saved; failures cost the full budget; extra inference calls reported separately",
        "paired_states": len(states), "paired_episodes": sum(map(len, states.values())),
        "mean_action_steps_saved": float(values.mean()) if len(values) else None,
        "bootstrap_95ci": interval,
        "state_effects": {f"task{t}_init{s}": float(np.mean(v)) for (t, s), v in states.items()},
        "mean_inference_calls_delta": float(np.mean([np.mean(v) for v in calls.values()])) if calls else None,
    }


def paired_completion_interaction(rows, *, selected, random, blocked_selected, blocked_random,
                                  budget=520, seed=1901, bootstrap_replicates=10000):
    """Selection's physical-step saving without blocking minus its saving with blocking."""
    weights = {selected: -1, random: 1, blocked_selected: 1, blocked_random: -1}
    if len(weights) != 4:
        raise ValueError('interaction requires four distinct arms')
    table = completed_table(rows, weights)
    states = defaultdict(list)
    for key, entries in table.items():
        states[key[:2]].append(sum(weights[arm] * restricted_completion_steps(row, budget=budget)
                                  for arm, row in entries.items()))
    values = np.array([np.mean(v) for v in states.values()])
    interval = None
    if len(values) > 1:
        draws = np.random.default_rng(seed).choice(values, size=(bootstrap_replicates, len(values))).mean(1)
        interval = np.quantile(draws, [.025, .975]).tolist()
    return {
        'scope': 'Exploratory physical-step interaction; positive means blocking reduces the selected-versus-random step saving. This is not task-success mediation.',
        'cost_weights': weights, 'failure_cost': budget,
        'paired_states': len(states), 'paired_episodes': sum(map(len, states.values())),
        'mean_action_step_interaction': float(values.mean()) if len(values) else None,
        'bootstrap_95ci': interval,
        'state_effects': {f'task{t}_init{s}': float(np.mean(v)) for (t, s), v in states.items()},
    }


def completion_budget_curves(rows, arms, *, budget=520):
    if budget <= 0 or not arms or len(arms) != len(set(arms)):
        raise ValueError("positive budget and unique nonempty arms are required")
    table = completed_table(rows, arms)
    states = defaultdict(list)
    for key, entries in table.items():
        states[key[:2]].append(entries)
    thresholds = np.arange(budget + 1)
    output = {"scope": "same completed state/seed units for every displayed arm; seeds averaged within states",
              "paired_states": len(states), "paired_episodes": len(table), "action_budgets": thresholds.tolist(), "arms": {}}
    for arm in arms:
        curves, costs, calls = [], [], []
        for entries in states.values():
            curves.append(np.mean([bool(e[arm]["success"]) & (thresholds >= e[arm]["policy_steps"]) for e in entries], axis=0))
            costs.append(np.mean([restricted_completion_steps(e[arm], budget=budget) for e in entries]))
            calls.append(np.mean([e[arm]["inference_calls"] for e in entries]))
        output["arms"][arm] = {
            "success_at_budget": np.mean(curves, axis=0).tolist() if curves else [],
            "restricted_mean_completion_steps": float(np.mean(costs)) if costs else None,
            "mean_inference_calls": float(np.mean(calls)) if calls else None,
        }
    return output
