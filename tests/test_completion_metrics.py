import numpy as np
import pytest

from imagined_future.completion_metrics import completion_budget_curves, paired_completion_efficiency, paired_completion_interaction, restricted_completion_steps


def row(state, seed, arm, success, steps, calls=1, status="complete"):
    return dict(task_id=0, initial_state_index=state, seed=seed, arm=arm, success=success,
                policy_steps=steps, inference_calls=calls, status=status)


def test_early_failure_is_not_fast_completion():
    assert restricted_completion_steps(row(0, 1, "a", False, 2), budget=520) == 520
    assert restricted_completion_steps(row(0, 1, "a", True, 100), budget=520) == 100
    with pytest.raises(ValueError):
        restricted_completion_steps(row(0, 1, "a", False, 2, status="error"), budget=520)


def test_efficiency_averages_seeds_within_states_and_keeps_compute_cost():
    rows = [row(0, 1, "a", True, 100, calls=5), row(0, 1, "b", True, 200),
            row(0, 2, "a", True, 200, calls=5), row(0, 2, "b", True, 200),
            row(1, 1, "a", False, 10, calls=5), row(1, 1, "b", True, 200)]
    result = paired_completion_efficiency(rows, "a", "b")
    assert result["paired_states"] == 2 and result["paired_episodes"] == 3
    assert result["mean_action_steps_saved"] == -135
    assert result["mean_inference_calls_delta"] == 4


def test_curves_use_same_units_and_do_not_promote_errors_to_failures():
    rows = [row(0, 1, "a", True, 10), row(0, 1, "b", False, 2),
            row(1, 1, "a", True, 5), row(1, 1, "b", False, 2, status="error")]
    result = completion_budget_curves(rows, ["a", "b"], budget=20)
    assert result["paired_states"] == 1
    np.testing.assert_array_equal(result["arms"]["a"]["success_at_budget"], [0] * 10 + [1] * 11)
    assert result["arms"]["b"]["restricted_mean_completion_steps"] == 20
    assert sum(result["arms"]["b"]["success_at_budget"]) == 0


def test_pathway_cost_interaction_matches_seeds_and_penalizes_early_failures():
    rows = []
    for state, seed, costs in [(0, 1, [100, 200, 180, 200]), (0, 2, [180, 200, 200, 200]),
                               (1, 1, [1, 200, 2, 200])]:
        for arm, steps in zip(['selected', 'random', 'blocked_selected', 'blocked_random'], costs, strict=True):
            rows.append(row(state, seed, arm, not (state == 1 and arm in ['selected', 'blocked_selected']), steps))
    rows.append(row(2, 1, 'selected', True, 1))  # Unmatched condition must not affect the estimate.
    result = paired_completion_interaction(rows, selected='selected', random='random',
        blocked_selected='blocked_selected', blocked_random='blocked_random')
    assert result['paired_states'] == 2 and result['paired_episodes'] == 3
    assert result['state_effects'] == {'task0_init0': 50.0, 'task0_init1': 0.0}
    assert result['mean_action_step_interaction'] == 25
