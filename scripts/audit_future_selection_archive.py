#!/usr/bin/env python3
"""Audit earlier selection runs separately from a new prospective campaign."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(root: Path):
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        report = json.loads(path.read_text())
        if "candidate_success_rates" not in report:
            continue
        rates = report["candidate_success_rates"]
        if isinstance(rates, dict):
            ids = sorted(rates, key=int)
            values = np.array([rates[i] for i in ids], dtype=float)
            scores = -np.array([report["goal_distances"][i] for i in ids], dtype=float)
        else:
            values = np.array(rates, dtype=float)
            scores = np.array(report["predicted_values"], dtype=float)
        i, j = np.triu_indices(len(values), 1)
        identifiable = (values[i] != values[j]) & (scores[i] != scores[j])
        concordance = np.sign((scores[i] - scores[j]) * (values[i] - values[j]))
        rows.append({
            "unit": path.parent.name, "source": str(path),
            "rates": report["success_rates"], "candidate_count": len(values),
            "random_expected_success": float(values.mean()),
            "observed_candidate_oracle": float(values.max()),
            "candidate_success_range": float(np.ptp(values)),
            "ranking_pairwise_accuracy": float(np.mean(concordance[identifiable] > 0)) if identifiable.any() else None,
            "informative_candidate_pairs": int(identifiable.sum()),
        })
    contrasts = {}
    for treatment, control in [
        ("best_candidate_direct", "random_candidate"),
        ("best_inserted", "random_candidate"),
        ("best_inserted", "best_candidate_direct"),
        ("best_inserted", "worst_inserted"),
    ]:
        effects = np.array([r["rates"][treatment] - r["rates"][control] for r in rows], dtype=float)
        estimates = np.random.default_rng(1901).choice(effects, size=(10000, len(effects))).mean(1) if len(effects) else None
        contrasts[f"{treatment}_minus_{control}"] = {
            "mean": float(effects.mean()) if len(effects) else None,
            "positive_units": int(np.sum(effects > 0)),
            "bootstrap_95ci": np.quantile(estimates, [.025, .975]).tolist() if len(effects) > 1 else None,
        }
    return {"units": len(rows), "contrasts": contrasts, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "scope": "historical exploratory audit; process blocks remain separate; no new model runs",
        "oracle_caveat": "observed candidate oracle uses executed outcomes and is optimistic; it is not a deployable selector",
        "studies": {root.name: summarize(root) for root in args.roots},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: {"units": d["units"], "contrasts": d["contrasts"]} for name, d in result["studies"].items()}, indent=2))


if __name__ == "__main__":
    main()
