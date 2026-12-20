"""Outcome-blind selection and paired analysis for capability experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CapabilityArm:
    name: str
    candidates: int = 4
    noise_scope: str = "all"
    scorer: str = "value"
    transfer: str = "none"
    strength: float = 1.0
    active_calls: tuple[int, ...] | None = None
    attention_scope: str = "none"
    attention_gate: float = 0.0

    def __post_init__(self) -> None:
        if self.candidates < 1 or self.noise_scope not in {"all", "future", "action"}:
            raise ValueError("invalid candidate count or noise scope")
        if self.scorer not in {"random", "value", "vision", "vision_feasible", "drawer"}:
            raise ValueError("invalid scorer")
        if self.transfer not in {"none", "all", "wrist", "primary", "self"}:
            raise ValueError("invalid transfer modality")
        if not 0 <= self.strength <= 1:
            raise ValueError("strength must be in [0, 1]")
        if self.attention_scope not in {"none", "future", "current", "random", "identity"} or not 0 <= self.attention_gate <= 1:
            raise ValueError("invalid attention intervention")
        if self.active_calls is not None and (
            not self.active_calls or min(self.active_calls) < 0
            or len(set(self.active_calls)) != len(self.active_calls)
        ):
            raise ValueError("active calls must be nonempty, unique, and nonnegative")


ARMS = {
    arm.name: arm for arm in (
        CapabilityArm("native", candidates=1, scorer="random"),
        CapabilityArm("random2", candidates=2, scorer="random"),
        CapabilityArm("value2", candidates=2),
        CapabilityArm("self_refine2", candidates=1, scorer="random", transfer="self"),
        CapabilityArm("self_wrist2", candidates=1, scorer="random", transfer="wrist"),
        CapabilityArm("self_primary2", candidates=1, scorer="random", transfer="primary"),
        CapabilityArm("random4", scorer="random"),
        CapabilityArm("random5", candidates=5, scorer="random"),
        CapabilityArm("drawer4", scorer="drawer"),
        CapabilityArm("drawer5", candidates=5, scorer="drawer"),
        CapabilityArm("drawer4_all", scorer="drawer", transfer="all"),
        CapabilityArm("drawer4_wrist", scorer="drawer", transfer="wrist"),
        CapabilityArm("random4_all", scorer="random", transfer="all"),
        CapabilityArm("value4"),
        CapabilityArm("value5", candidates=5),
        CapabilityArm("future_search4", noise_scope="future"),
        CapabilityArm("action_search4", noise_scope="action"),
        CapabilityArm("future_random4", noise_scope="future", scorer="random"),
        CapabilityArm("action_random4", noise_scope="action", scorer="random"),
        CapabilityArm("value4_all", transfer="all"),
        CapabilityArm("value4_wrist", transfer="wrist"),
        CapabilityArm("random4_wrist", transfer="wrist", scorer="random"),
        CapabilityArm("value4_wrist_future_block", transfer="wrist", attention_scope="future", attention_gate=1.0),
        CapabilityArm("random4_wrist_future_block", transfer="wrist", scorer="random", attention_scope="future", attention_gate=1.0),
        CapabilityArm("value4_wrist_current_block", transfer="wrist", attention_scope="current", attention_gate=1.0),
        CapabilityArm("random4_wrist_current_block", transfer="wrist", scorer="random", attention_scope="current", attention_gate=1.0),
        CapabilityArm("value4_wrist_identity", transfer="wrist", attention_scope="identity"),
        CapabilityArm("value4_primary", transfer="primary"),
        CapabilityArm("value4_wrist_half", transfer="wrist", strength=0.5),
        CapabilityArm("value4_wrist_early", transfer="wrist", active_calls=(0,)),
        CapabilityArm("self_clamp", scorer="random", transfer="self"),
        CapabilityArm("vision4", scorer="vision"),
        CapabilityArm("vision4_wrist", scorer="vision", transfer="wrist"),
        CapabilityArm("vision_feasible4", scorer="vision_feasible"),
        CapabilityArm("future_gate_half", candidates=1, attention_scope="future", attention_gate=0.5),
        CapabilityArm("future_gate_full", candidates=1, attention_scope="future", attention_gate=1.0),
        CapabilityArm("current_gate_half", candidates=1, attention_scope="current", attention_gate=0.5),
        CapabilityArm("current_gate_full", candidates=1, attention_scope="current", attention_gate=1.0),
        CapabilityArm("random_gate_half", candidates=1, attention_scope="random", attention_gate=0.5),
        CapabilityArm("attention_identity", candidates=1, attention_scope="identity"),
    )
}


def derived_seed(*coordinates: int) -> int:
    """Stable independent RNG streams; never depend on arm or observed outcome."""
    return int(np.random.SeedSequence(coordinates).generate_state(1)[0] % (2**31 - 1))


def select_candidate(scores: Sequence[float], *, random_seed: int, random: bool = False) -> int:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("candidate scores must be a nonempty finite vector")
    generator = np.random.default_rng(random_seed)
    eligible = np.arange(len(values)) if random else np.flatnonzero(values == values.max())
    return int(generator.choice(eligible))


def freeze_json(path: Path, value: Any) -> str:
    """Create a selection/protocol record once, before environment execution."""
    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(content)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    return hashlib.sha256(content.encode()).hexdigest()


def arm_manifest(names: Sequence[str]) -> list[dict[str, Any]]:
    if len(names) != len(set(names)):
        raise ValueError("arm names must be unique")
    return [asdict(ARMS[name]) for name in names]


def paired_success_difference(
    rows: Sequence[dict[str, Any]], treatment: str, control: str, *, seed: int = 1901,
    bootstrap_replicates: int = 10000,
) -> dict[str, Any]:
    """Average paired rollout seeds within state before resampling states."""
    table: dict[tuple[int, int, int], dict[str, bool]] = {}
    for row in rows:
        if row.get("status") != "complete" or row["arm"] not in {treatment, control}:
            continue
        key = (int(row["task_id"]), int(row["initial_state_index"]), int(row["seed"]))
        if row["arm"] in table.setdefault(key, {}):
            raise ValueError(f"duplicate completed episode {key} {row['arm']}")
        table[key][row["arm"]] = bool(row["success"])
    states: dict[tuple[int, int], list[float]] = {}
    for key, arms in table.items():
        if treatment in arms and control in arms:
            states.setdefault(key[:2], []).append(float(arms[treatment]) - float(arms[control]))
    values = np.array([np.mean(x) for x in states.values()], dtype=np.float64)
    result: dict[str, Any] = {
        "treatment": treatment, "control": control, "paired_states": len(states),
        "paired_episodes": sum(map(len, states.values())),
        "state_effects": {f"task{t}_init{s}": float(np.mean(v)) for (t, s), v in states.items()},
        "mean_success_difference": float(values.mean()) if len(values) else None,
        "bootstrap_95ci": None,
    }
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        estimates = rng.choice(values, size=(bootstrap_replicates, len(values))).mean(axis=1)
        result["bootstrap_95ci"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return result


def paired_success_interaction(rows, *, selected, random, blocked_selected, blocked_random,
                               bootstrap_replicates=10000, seed=1901):
    """Difference in selection gains, requiring all four arms for each seed."""
    weights = {selected: 1, random: -1, blocked_selected: -1, blocked_random: 1}
    if len(weights) != 4:
        raise ValueError("interaction requires four distinct arms")
    table = {}
    for row in rows:
        if row.get("status") != "complete" or row["arm"] not in weights:
            continue
        key = (int(row["task_id"]), int(row["initial_state_index"]), int(row["seed"]))
        if row["arm"] in table.setdefault(key, {}):
            raise ValueError("duplicate completed interaction episode")
        table[key][row["arm"]] = float(row["success"])
    states = {}
    for key, values in table.items():
        if set(values) == set(weights):
            states.setdefault(key[:2], []).append(sum(weights[arm] * value for arm, value in values.items()))
    means = np.array([np.mean(values) for values in states.values()])
    interval = None
    if len(means) > 1:
        draws = np.random.default_rng(seed).choice(means, size=(bootstrap_replicates, len(means))).mean(1)
        interval = np.quantile(draws, [.025, .975]).tolist()
    return {"scope": "controlled interaction; positive means blocking reduces the selected-versus-random gain",
            "arms_and_weights": weights, "paired_states": len(states),
            "paired_episodes": sum(map(len, states.values())),
            "mean": float(means.mean()) if len(means) else None, "bootstrap_95ci": interval,
            "state_effects": {f"task{t}_init{s}": float(np.mean(v)) for (t, s), v in states.items()}}
