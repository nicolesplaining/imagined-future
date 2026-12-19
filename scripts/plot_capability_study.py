#!/usr/bin/env python3
"""Render complete, missing, and failed capability trials alongside paired effects."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

from imagined_future.capability import paired_success_difference
from imagined_future.completion_metrics import completion_budget_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--control", default="native")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.run_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    arms = protocol["arms"]
    units = [(task, state, seed) for state in protocol["initial_states"]
             for task in protocol["task_ids"] for seed in protocol["seeds"]]
    rows = [json.loads(path.read_text()) for path in args.run_dir.glob("*/summary.json")
            if ".interrupted_" not in path.parent.name]
    table = {(r["task_id"], r["initial_state_index"], r["seed"], r["arm"]): r for r in rows}
    grid = np.full((len(units), len(arms)), -1, dtype=int)
    for i, unit in enumerate(units):
        for j, arm in enumerate(arms):
            row = table.get((*unit, arm))
            if row:
                grid[i, j] = int(row["success"]) if row["status"] == "complete" else -2
    palette = ListedColormap(["#b178a6", "#e8e8e8", "#d69880", "#5caa8a"])
    norm = BoundaryNorm([-2.5, -1.5, -.5, .5, 1.5], palette.N)
    figure, axis = plt.subplots(figsize=(max(10, len(arms) * .65), max(4, len(units) * .32 + 2)))
    axis.imshow(grid, cmap=palette, norm=norm, aspect="auto")
    axis.set_xticks(range(len(arms)), arms, rotation=55, ha="right", fontsize=9)
    axis.set_yticks(range(len(units)), [f"Task {t} · init {s} · seed {r}" for t, s, r in units], fontsize=9)
    for i, unit in enumerate(units):
        for j, arm in enumerate(arms):
            row = table.get((*unit, arm))
            if row and row["status"] == "complete":
                axis.text(j, i, str(row["policy_steps"]), ha="center", va="center", fontsize=8)
    axis.set_title(f"{args.run_dir.name}: all prespecified trials\nNumbers show executed action steps", pad=14)
    axis.legend(handles=[Patch(color=color, label=label) for color, label in
                         [("#5caa8a", "Success"), ("#d69880", "Timeout/failure"),
                          ("#b178a6", "Error or smoke; excluded"), ("#e8e8e8", "Pending/unobserved")]],
                loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"trial_outcomes.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(figure)

    curves = completion_budget_curves(rows, arms, budget=protocol["max_policy_steps"])
    if curves["paired_states"]:
        groups = {
            "Candidate search": ["native", "random4", "value4", "value5", "future_search4", "action_search4", "future_random4"],
            "Future content": ["native", "value4", "value4_wrist", "value4_primary", "value4_all", "self_clamp"],
            "Visual ranking": ["native", "random4", "value4", "vision4", "vision4_wrist", "vision_feasible4"],
            "Attention pathway": ["native", "future_gate_half", "future_gate_full", "current_gate_half", "random_gate_half", "attention_identity"],
        }
        if 'value4_wrist_future_block' in arms:
            groups = {
                'Direct-action controls': ['native', 'random4', 'value4', 'value5'],
                'Wrist-future transfer': ['native', 'value4', 'value4_wrist', 'random4_wrist'],
                'Future interface blocked': ['native', 'value4_wrist', 'random4_wrist', 'value4_wrist_future_block', 'random4_wrist_future_block'],
                'Current-state disruption control': ['native', 'value4_wrist', 'random4_wrist', 'value4_wrist_current_block', 'random4_wrist_current_block'],
            }
        if 'self_refine2' in arms:
            groups = {
                'Two-generation direct-action controls': ['native', 'random2', 'value2'],
                'Full future self-refinement': ['native', 'random2', 'value2', 'self_refine2'],
                'Wrist future self-refinement': ['native', 'random2', 'value2', 'self_wrist2'],
                'Primary future self-refinement': ['native', 'random2', 'value2', 'self_primary2'],
            }
        figure, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
        for axis, (title, candidates) in zip(axes.flat, groups.items(), strict=True):
            for name in candidates:
                if name in curves["arms"]:
                    axis.step(curves["action_budgets"], curves["arms"][name]["success_at_budget"],
                              where="post", label=name, linestyle="--" if name in {"native", "random4", "value4", "value5"} else "-")
            axis.set_title(title)
            axis.set_ylim(-.02, 1.02)
            axis.set_xlim(0, protocol["max_policy_steps"])
            axis.set_xlabel("Physical action-step budget")
            axis.set_ylabel("Task success fraction")
            axis.legend(fontsize=8, loc="upper left")
            axis.spines[["top", "right"]].set_visible(False)
        figure.suptitle(f"{args.run_dir.name}: secondary completion-budget curves\n"
                       f"Identical matched units: {curves['paired_states']} states, {curves['paired_episodes']} state/seed pairs; inference cost differs", fontsize=12)
        figure.tight_layout(rect=(0, 0, 1, .94))
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"completion_budget_curves.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(figure)

    effects = [paired_success_difference(rows, arm, args.control) for arm in arms if arm != args.control]
    effects = [x for x in effects if x["paired_states"]]
    if not effects:
        return
    figure, axis = plt.subplots(figsize=(9, max(3, len(effects) * .38 + 1.8)))
    for i, effect in enumerate(effects):
        mean = effect["mean_success_difference"]
        interval = effect["bootstrap_95ci"]
        if interval is not None:
            axis.plot(interval, [i, i], color="#395a7f", linewidth=2)
        axis.plot(mean, i, "o", color="#395a7f")
        state_values = list(effect["state_effects"].values())
        axis.scatter(state_values, np.full(len(state_values), i) + .13,
                     s=12, alpha=.35, color="#395a7f")
    labels = [f"{e['treatment']}  (states={e['paired_states']}; episodes={e['paired_episodes']})" for e in effects]
    axis.set_yticks(range(len(effects)), labels, fontsize=9)
    axis.invert_yaxis()
    axis.axvline(0, color="#999999", linewidth=1, linestyle="--")
    axis.set_xlim(-1.05, 1.05)
    axis.set_xlabel(f"Paired success difference versus {args.control}")
    axis.set_title(f"{args.run_dir.name}: exploratory paired effects\nSeeds averaged within state; 95% state-bootstrap intervals")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"paired_effects_vs_{args.control}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
