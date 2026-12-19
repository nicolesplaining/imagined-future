from dataclasses import replace

import numpy as np

from imagined_future.future_calibration import (
    CandidatePool, candidate_features, crossfit_predictions, evaluate_predictions, fit_other_tasks,
)


def pool(task, values):
    actions = np.random.default_rng(1).normal(size=(4, 8, 3))
    return CandidatePool("block1", task + "_state", task, 101, 64, [1, 2, 3, 4],
                         candidate_features([1, 2, 3, 4], actions), np.asarray(values))


def test_held_out_outcomes_cannot_change_its_predictions():
    train = [pool("task_a", [0, 0, 1, 1]), pool("task_b", [1, 1, 0, 0]),
             pool("task_c", [0, 1, 0, 1])]
    original = crossfit_predictions(train, [train[0]])
    changed = [replace(train[0], success_rates=1 - train[0].success_rates), *train[1:]]
    assert crossfit_predictions(changed, [changed[0]]) == original
    assert all("task_a" not in fold["training_tasks"] for fold in original["folds"].values())


def test_features_ignore_candidate_order_and_constant_offsets():
    actions = np.random.default_rng(2).normal(size=(5, 8, 3))
    distances = np.arange(5)
    features = candidate_features(distances, actions)
    order = [3, 2, 4, 0, 1]
    changed = candidate_features((distances + 100)[order], (actions + 10)[order])
    np.testing.assert_allclose(changed, features[order], atol=1e-12)
    np.testing.assert_allclose(features.mean(0), 0, atol=1e-12)


def test_ties_average_outcomes_instead_of_privileging_candidate_id():
    source = pool("task_a", [0, 0, 1, 1])
    flat = replace(source, features=np.zeros_like(source.features))
    predictions = crossfit_predictions([pool("task_b", [1, 1, 0, 0])], [flat])
    evaluated = evaluate_predictions(predictions["predictions"], [flat])
    assert set(evaluated[0]["success"].values()) == {.5}


def test_balanced_pool_weighting_is_invariant_to_candidate_replication():
    first, second = pool("task_a", [0, 1, 0, 1]), pool("task_b", [1, 0, 0, 1])
    duplicated = replace(first, features=np.repeat(first.features, 2, axis=0),
                         success_rates=np.repeat(first.success_rates, 2))
    original, _ = fit_other_tasks([first, second], held_out_task="task_c", columns=(0, 1))
    changed, _ = fit_other_tasks([duplicated, second], held_out_task="task_c", columns=(0, 1))
    np.testing.assert_allclose(original, changed)
