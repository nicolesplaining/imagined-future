"""Task-held-out calibration of archived future scores against action controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np


FEATURES = (
    "negative_goal_distance", "goal_rank_squared", "action_consensus",
    "negative_action_path_length", "negative_action_second_difference",
)
MODELS = {"future_only_ridge": (0, 1), "action_only_ridge": (2, 3, 4),
          "future_plus_action_ridge": (0, 1, 2, 3, 4)}


def centered_standardized(values):
    values = np.asarray(values, dtype=float)
    centered = values - values.mean()
    scale = values.std()
    return centered / scale if scale > 1e-12 else np.zeros_like(values)


def candidate_features(distances, actions):
    distances, actions = np.asarray(distances, dtype=float), np.asarray(actions, dtype=float)
    if distances.ndim != 1 or actions.ndim != 3 or len(distances) != len(actions) or len(actions) < 2:
        raise ValueError("expected matching candidate distances and action trajectories")
    if actions.shape[1] < 3 or not np.isfinite(actions).all() or not np.isfinite(distances).all():
        raise ValueError("features need finite distances and at least three action steps")
    ranks = np.array([np.sum(distances < x) + .5 * (np.sum(distances == x) - 1) for x in distances])
    ranks = 2 * ranks / (len(ranks) - 1) - 1
    squared_rank = ranks**2
    consensus = -np.linalg.norm((actions - actions.mean(0)).reshape(len(actions), -1), axis=1)
    path_length = -np.linalg.norm(np.diff(actions, axis=1), axis=2).sum(1)
    roughness = -np.linalg.norm(np.diff(actions, n=2, axis=1), axis=2).mean(1)
    return np.column_stack((centered_standardized(-distances), squared_rank - squared_rank.mean(),
                            centered_standardized(consensus), centered_standardized(path_length),
                            centered_standardized(roughness)))


@dataclass
class CandidatePool:
    block: str
    unit: str
    task: str
    environment_seed: int
    branch_step: int
    candidate_seeds: list[int]
    features: np.ndarray
    success_rates: np.ndarray


def load_pool(path: Path) -> CandidatePool:
    report = json.loads(path.read_text())
    seeds = list(map(int, report["candidate_seeds"]))
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate candidate seeds")
    with np.load(path.with_name("first_chunks.npz"), allow_pickle=False) as data:
        actions = np.stack([data[f"candidate_{seed}"] for seed in seeds])
    features = candidate_features([report["goal_distances"][str(seed)] for seed in seeds], actions)
    rates = []
    for seed in seeds:
        outcomes = report["outcomes"][f"candidate_{seed}"]
        continuation = [int(x["continuation_seed"]) for x in outcomes]
        if sorted(continuation) != sorted(report["continuation_seeds"]) or len(set(continuation)) != len(continuation):
            raise ValueError("candidate continuation seeds are incomplete or duplicated")
        if not outcomes or not all(isinstance(x["success"], bool) for x in outcomes):
            raise ValueError("candidate outcomes must have explicit Boolean success labels")
        rates.append(np.mean([x["success"] for x in outcomes]))
    return CandidatePool(path.parent.parent.name, path.parent.name, report["task"],
                         int(report["environment_seed"]), int(report["branch_step"]),
                         seeds, features, np.asarray(rates))


def fit_other_tasks(pools, *, held_out_task, columns, regularization=1.0):
    if regularization <= 0:
        raise ValueError("ridge regularization must be positive")
    train = [p for p in pools if p.task != held_out_task]
    if not train:
        raise ValueError("no training tasks remain after holding out the evaluation task")
    gram = np.zeros((len(columns), len(columns)))
    target = np.zeros(len(columns))
    for pool in train:
        x = pool.features[:, columns]
        y = pool.success_rates - pool.success_rates.mean()
        gram += (x.T @ x) / len(x) / len(train)
        target += (x.T @ y) / len(x) / len(train)
    weights = np.linalg.solve(gram + regularization * np.eye(len(columns)), target)
    return weights, sorted(set(p.task for p in train))


def tied_maximizers(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("scores must be a nonempty finite vector")
    return np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-10, rtol=0))


def crossfit_predictions(training_pools, evaluation_pools, *, regularization=1.0):
    predictions, fitted = [], {}
    for pool in evaluation_pools:
        scores = {"nearest_goal": pool.features[:, 0], "action_consensus": pool.features[:, 2],
                  "random": np.zeros(len(pool.candidate_seeds))}
        for name, columns in MODELS.items():
            key = (pool.task, name)
            if key not in fitted:
                weights, train_tasks = fit_other_tasks(training_pools, held_out_task=pool.task,
                                                       columns=columns, regularization=regularization)
                fitted[key] = {"weights": weights.tolist(), "training_tasks": train_tasks,
                               "features": [FEATURES[i] for i in columns]}
            scores[name] = pool.features[:, columns] @ np.asarray(fitted[key]["weights"])
        predictions.append({
            "block": pool.block, "unit": pool.unit, "task": pool.task,
            "environment_seed": pool.environment_seed, "branch_step": pool.branch_step,
            "candidate_seeds": pool.candidate_seeds, "features": pool.features.tolist(),
            "scores": {name: values.tolist() for name, values in scores.items()},
            "selected_seeds": {name: [pool.candidate_seeds[i] for i in tied_maximizers(values)]
                               for name, values in scores.items()},
        })
    return {"folds": {f"{task}:{model}": value for (task, model), value in fitted.items()},
            "predictions": predictions}


def evaluate_predictions(predictions, pools):
    lookup = {(p.block, p.unit): p for p in pools}
    rows = []
    for prediction in predictions:
        pool = lookup[(prediction["block"], prediction["unit"])]
        rates = dict(zip(pool.candidate_seeds, pool.success_rates, strict=True))
        rows.append({"block": pool.block, "unit": pool.unit, "task": pool.task,
                     "success": {name: float(np.mean([rates[s] for s in seeds]))
                                 for name, seeds in prediction["selected_seeds"].items()}})
    return rows
