from __future__ import annotations

import json

import numpy as np
import pytest

from imagined_future.capability import (
    CapabilityArm, derived_seed, freeze_json, paired_success_difference, paired_success_interaction, select_candidate,
)


def test_candidate_choice_and_ties_are_repeatable_without_global_rng_changes():
    np.random.seed(123)
    before = np.random.get_state()
    assert select_candidate([0.1, 0.9, 0.2], random_seed=7) == 1
    assert select_candidate([1, 1, 0], random_seed=7) == select_candidate([1, 1, 0], random_seed=7)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert select_candidate([0, 100, 0], random_seed=3, random=True) == select_candidate([100, 0, 100], random_seed=3, random=True)


@pytest.mark.parametrize("scores", [[], [np.nan], [np.inf], [[1, 2]]])
def test_bad_scores_fail_instead_of_selecting(scores):
    with pytest.raises(ValueError):
        select_candidate(scores, random_seed=1)


def test_frozen_selection_cannot_be_overwritten(tmp_path):
    path = tmp_path / "selection.json"
    digest = freeze_json(path, {"selected": 2})
    assert len(digest) == 64
    with pytest.raises(FileExistsError):
        freeze_json(path, {"selected": 0})
    assert json.loads(path.read_text())["selected"] == 2


def test_analysis_pairs_seeds_and_weights_states_equally():
    rows = []
    for state, seeds in [(0, [1, 2, 3]), (1, [1])]:
        for seed in seeds:
            for arm in ["treatment", "control"]:
                rows.append(dict(task_id=0, initial_state_index=state, seed=seed, arm=arm,
                                 status="complete", success=arm == "treatment" and state == 0))
    rows.append(dict(task_id=0, initial_state_index=2, seed=1, arm="treatment", status="complete", success=True))
    rows.append(dict(task_id=0, initial_state_index=3, seed=1, arm="control", status="error", success=False))
    result = paired_success_difference(rows, "treatment", "control", bootstrap_replicates=100)
    assert result["paired_states"] == 2
    assert result["paired_episodes"] == 4
    assert result["mean_success_difference"] == 0.5
    with pytest.raises(ValueError, match="duplicate"):
        paired_success_difference(rows + [rows[0]], "treatment", "control")


def test_seed_streams_distinguish_query_and_candidate():
    seeds = [derived_seed(4, 41, 701, q, c) for q in range(20) for c in range(4)]
    assert len(set(seeds)) == len(seeds)
    assert seeds[0] == derived_seed(4, 41, 701, 0, 0)


def test_invalid_interventions_rejected():
    with pytest.raises(ValueError):
        CapabilityArm("bad", strength=1.1)
    with pytest.raises(ValueError):
        CapabilityArm("bad", active_calls=())


def test_interaction_requires_complete_seed_quartets_before_state_averaging():
    rows = []
    for state, seed, successes in [(0, 1, [1, 0, 0, 0]), (0, 2, [0, 0, 0, 0]), (1, 1, [0, 0, 1, 0])]:
        for arm, success in zip(["selected", "random", "blocked_selected", "blocked_random"], successes):
            rows.append(dict(task_id=0, initial_state_index=state, seed=seed, arm=arm,
                             status="complete", success=bool(success)))
    rows.append(dict(task_id=0, initial_state_index=2, seed=1, arm="selected", status="complete", success=True))
    result = paired_success_interaction(rows, selected="selected", random="random",
                                        blocked_selected="blocked_selected", blocked_random="blocked_random")
    assert result["paired_states"] == 2 and result["paired_episodes"] == 3
    assert result["mean"] == -.25
