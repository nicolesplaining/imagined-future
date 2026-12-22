#!/usr/bin/env python3
"""Build a short mentor update using the reference deck's default layouts.

Requires python-pptx, matplotlib, and Pillow. Uses archived findings only.
Every result slide pairs a short conclusion with a figure or native table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/nicolesplaining/imagined-future/blob/44ff90b"
HF = "https://huggingface.co/datasets/nicolesplaining/imagined-future-capability-20261219"
MECHANISM = f"{GITHUB}/results/cosmos3_mechanism_v1/aggregate_summary.json"
RECOVERY = f"{HF}/blob/c08a9f313699c20202563769842ee85a58365cb9/contact_pilot_20261221/findings.json"

SLIDES = [
    {
        "title": "updates 12/22",
        "bullets": ["nicole + harsh"],
        "notes": "A short update since the NeurIPS workshop paper. The story is: establish causal steering, localize its influence, then ask whether controlling it can improve task completion. No experiments were restarted for this presentation.",
        "sources": [],
    },
    {
        "title": "what we wanted to learn",
        "bullets": [
            "the paper showed that inserting another rollout's predicted future makes the action follow that rollout",
            "we then asked: where and when does this happen inside the model?",
            "the longer-term goal is to use this control to improve task success",
        ],
        "notes": "The paper's core result was immediate-action and one-chunk endpoint steering. Its population Cosmos 3 pathway intervention replaced future-token keys and values across all 36 layers. This update first presents the narrower timing and layer tests, then the capability experiments. Steering and improved task completion are separate claims.",
        "sources": [f"{GITHUB}/paper/main.tex"],
    },
    {
        "title": "we localized the effect to the middle layers",
        "bullets": [
            "we restore the original future information in selected layers",
        ],
        "evidence": "layers",
        "notes": "Metric explanation: a steering score of 0 means no movement along the original-to-donor action direction; 1 means reaching the donor position along that direction. It is a projection of the entire action chunk, not a task-success rate, and can exceed 1. A drop of 0.36 means subtracting 0.36 from that directional score, not a 36-percentage-point success change. Across the same 22 selected states and six RoboLab tasks, donor action projection averaged 0.987. Restoring recipient future K/V in layers 12–23 removed 0.658 projection units [0.601, 0.712]. Layer 16 alone removed 0.360 [0.272, 0.453]; layer 16 was selected on excluded calibration tasks. Early layers 0–11 removed 0.007, late layers 24–35 removed 0.179, and all 36 removed 0.866. Intervals are descriptive state-bootstrap intervals. Overlapping layer interventions are not additive causal shares. This is layer/interface localization, not a fully understood circuit or evidence that all relevant computation lies in one layer.",
        "sources": [MECHANISM],
    },
    {
        "title": "one late insertion is enough for strong steering",
        "bullets": [
            "insert the donor future once, or enforce it throughout generation",
        ],
        "evidence": "timing",
        "notes": "This is the native-state insertion experiment, not a single-call clean-target clamp. Insert the donor's recorded noisy future state at the matching sampler call and preserve that call's model clean estimate at the sampler boundary; other calls remain native. Late-call action projection was 0.981 [0.969, 0.991], compared with 0.987 [0.968, 1.005] for all-call enforcement in this suite. The result concerns directional action steering, not identical full actions or task-success equivalence. Only the early call-0 condition was physically executed in this timing suite. These are selected saved states, not a random-state population.",
        "sources": [MECHANISM],
    },
    {
        "title": "the action follows the future we choose",
        "bullets": [
            "same phone/bin state; insert either of two predicted futures",
        ],
        "evidence": "donor_example",
        "notes": "Actual archived example: SmartphoneInBinTask, environment seed 101, branch step 64, recipient seed 223. Future A is native seed 227 (the frozen donor); future B is native seed 211 (the prespecified natural control). Pair interventions 223_from_227 and 223_from_211 have full-action donor projections 1.023 and 1.004 and identify the respective donor as the nearest native action. The chart asks: how far is the new action from the chosen donor action? Before insertion, define that distance as 100%; afterwards it is 15.25% for future A and 9.92% for future B. Lower means closer, and 0% means identical model outputs. It is NOT 85%/90% task success, percentage of correct actions, or physical distance. Calculation: flatten the complete 32-step by 8-coordinate action chunk and take its Euclidean distance from the donor, divided by the original action-to-donor distance, times 100. All coordinates and steps are included, using the archived model-output scale. The raw distances are 4.3015 to 0.6560 for A and 2.9870 to 0.2962 for B. These pair swaps were not physically executed, so this is an actual model-output example rather than a robot trajectory. Values come directly from actions.npz. The earlier label action coordinate 2 referred only to the second raw output value; it was not a Cartesian y-coordinate, and the replacement avoids relying on an individual coordinate. Five native branches give 20 ordered swaps per state. All 440 swaps across 22 selected saved states identified the correct nearest native action. Mean projection toward the selected donor was 0.981 [0.970, 0.990]. Donor action coordinates were never inserted. Swaps within a state are repeated measures, not independent population samples. This demonstrates donor-specific action control within the selected states, not guaranteed success or consequence reasoning.",
        "sources": [
            MECHANISM,
            f"{GITHUB}/results/cosmos3_mechanism_v1/SmartphoneInBinTask_seed_101/summary.json",
            f"{GITHUB}/results/cosmos3_mechanism_v1/SmartphoneInBinTask_seed_101/actions.npz",
        ],
    },
    {
        "title": "future selection has not yet shown a success gain",
        "bullets": [
            "Cosmos Policy drawer task: success on the same 13 seeds",
        ],
        "evidence": "selection",
        "notes": "This is a transition from the Cosmos 3 mechanistic experiments to a separate Cosmos Policy capability study, not a claim that the middle-layer result itself produced the recovery. Broad rankings and explicit drawer-goal rankings did not establish a reliable benefit over direct-action, random, and self-future controls. In the drawer campaign, all 60 failures among 95 completed episodes had bowl-inside true but drawer-closed false. Two exact-replay diagnostic cases showed that seating the bowl flat/deeper allowed the same recorded push to finish the task; unchanged replay stayed open. These simulator state edits establish obstruction in those cases, not deployable policy gains. The task/state is one selected LIBERO drawer condition.",
        "sources": [
            f"{HF}/tree/main/campaign_v1",
            f"{HF}/tree/main/drawer_goal_20261220",
            RECOVERY,
        ],
    },
    {
        "title": "the bowl placement blocks the drawer",
        "bullets": [
            "same recorded push; change only the bowl's simulator state",
        ],
        "evidence": "physics",
        "notes": "All 60 failures among 95 completed drawer-campaign episodes had the bowl inside but the drawer open. This association motivated exact replay of two failed native cases. Leaving the bowl unchanged gave no closure; removing it allowed closure but not full task success because the bowl was outside; seating it flat/deeper allowed the same recorded actions to complete the task in both cases. These privileged simulator edits are causal diagnostics in two cases, not policy improvements. Preintervention drawer replay error was zero for each case.",
        "sources": [RECOVERY],
    },
    {
        "title": "targeting the failure recovered two runs",
        "bullets": [
            "change one action chunk, then return to the normal policy",
        ],
        "evidence": "recovery",
        "notes": "Small conditional pilot: four previously failed native trajectories from one LIBERO task/initial state, five arms, 20 complete continuations. After a shared prefix, change one 16-action chunk at step 144, then continue natively under the original total 520-action budget. Native 0/4; direct hold-gripper 2/4; deeper plus hold 2/4; self-future control 0/4; future-proprio edit 1/4. Direct hold recovered one of the first two cases and one of the two follow-up cases. The future edit recovered one screening case but 0/2 follow-up cases; its intended inward placement change was not achieved. These are selected-failure recovery counts, not a population success-rate gain. The evidence supports a useful physical diagnosis and a direct-action pilot, not reliable future-based capability improvement. Exact native replay and intervention payload audits passed.",
        "sources": [RECOVERY],
    },
    {
        "title": "why steering may not improve task success",
        "bullets": [
            "choosing: a better-looking future may not predict successful execution",
            "controlling: our future edit did not produce the intended deeper placement",
            "persisting: one changed chunk may be undone by later actions",
            "transfer: strong steering in Cosmos 3 may not carry over to the Cosmos Policy drawer task",
        ],
        "notes": "Possible explanations, not established causes of the negative capability result. Choosing: the ranking signal may miss decisive contact geometry or the predicted future may be inaccurate; a bowl visibly inside is insufficient if it jams the drawer. The two exact-replay controls establish obstruction in those cases but do not establish that prediction or ranking errors caused all failures. Candidate sets may also lack a useful recovery. Controlling: the future-proprio edit did not produce its intended inward/deeper physical placement change; it recovered 1/4 cases, versus 2/4 for direct hold, and 0/2 follow-up cases. This observed mismatch is distinct from the untested hypotheses. Persisting: a one-chunk intervention is followed by the native policy, so later actions could erase a local benefit; we have not isolated that cause. Transfer: the 440/440 donor-identification result uses selected Cosmos 3 states, while the drawer recovery pilot uses Cosmos Policy, a different model and intervention. Strong native-future transplantation does not guarantee precise semantic control by an edited future. These results do not show future steering cannot help. An eventual next test should first verify control over the specific release/placement behavior, then test completion on fresh paired seeds against direct control. That experiment remains paused; no GPU jobs were restarted for this deck.",
        "sources": [
            MECHANISM,
            RECOVERY,
            f"{HF}/tree/main/drawer_goal_20261220",
            f"{HF}/tree/149507cb9aecdc78d378522b49e1dc12927b3cf6/release_pilot_20261221",
        ],
    },
]


def prepare_evidence(output_dir):
    """Read the archived reports, retaining exact values for figures and tables."""
    paths = {
        "mechanism": ROOT / "results/cosmos3_mechanism_v1/aggregate_summary.json",
        "drawer": ROOT / "results/drawer_goal_20261220/drawer_goal_results.json",
        "physics": ROOT / "results/contact_pilot_20261221/contact_control_report.json",
        "recovery": ROOT / "results/contact_pilot_20261221/findings.json",
    }
    raw = {key: json.loads(path.read_text()) for key, path in paths.items()}
    metrics = raw["mechanism"]["metrics"]
    grouped = defaultdict(Counter)
    for path in sorted(paths["mechanism"].parent.glob("*/summary.json")):
        report = json.loads(path.read_text())
        counts = grouped[report["task"]]
        counts["states"] += 1
        for name, result in report["interventions"].items():
            if name.startswith("pair_"):
                counts["swaps"] += 1
                counts["correct"] += bool(result["correct_action_donor_top1"])
    assert sum(c["states"] for c in grouped.values()) == 22
    assert sum(c["swaps"] for c in grouped.values()) == 440
    evidence = {}
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    layer_keys = [
        "kv_loss_layers_00_11",
        "kv_loss_layers_12_23",
        "kv_loss_layers_24_35",
        "kv_loss_layer_16",
        "kv_loss_all_layers",
    ]
    layer_names = [
        "early: layers 0–11",
        "middle: layers 12–23",
        "late: layers 24–35",
        "layer 16 only",
        "all 36 layers",
    ]
    fig, ax = plt.subplots(figsize=(8.8, 3.25))
    means = [metrics[k]["mean"] for k in layer_keys]
    errors = [
        [metrics[k]["mean"] - metrics[k]["lower"] for k in layer_keys],
        [metrics[k]["upper"] - metrics[k]["mean"] for k in layer_keys],
    ]
    colors = ["#AAAAAA", "#3778A8", "#AAAAAA", "#3778A8", "#777777"]
    ax.barh(
        range(5),
        means,
        xerr=errors,
        color=colors,
        height=0.55,
        error_kw={"capsize": 3, "elinewidth": 1.2, "ecolor": "#333333"},
    )
    ax.set_yticks(range(5), layer_names, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("drop in steering score after patching", fontsize=12)
    ax.tick_params(axis="x", labelsize=11)
    for i, key in enumerate(layer_keys):
        ax.text(
            metrics[key]["upper"] + 0.015,
            i,
            f"{metrics[key]['mean']:.3f}",
            va="center",
            fontsize=12,
        )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.grid(alpha=0.15)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            figure_dir / f"layer_patching.{ext}",
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.06,
        )
    plt.close(fig)
    evidence["layers"] = {
        "image": "figures/layer_patching.png",
        "caption": f"Unpatched steering = {metrics['predicted_donor_action']['mean']:.3f}; scale: 0 = recipient, 1 = donor direction.\n22 selected states / 6 tasks; 95% state-bootstrap intervals. Layer effects are not additive.",
        "metrics": {k: metrics[k] for k in layer_keys},
    }
    timing_keys = [f"state_insert_step_{i}_action" for i in range(4)] + [
        "predicted_donor_action"
    ]
    timing_labels = [
        "once: early (call 0)",
        "once: call 1",
        "once: call 2",
        "once: late (call 3)",
        "enforced at every call",
    ]
    evidence["timing"] = {
        "headers": ["future insertion", "action steering", "95% interval"],
        "rows": [
            [
                label,
                f"{metrics[key]['mean']:.3f}",
                f"[{metrics[key]['lower']:.3f}, {metrics[key]['upper']:.3f}]",
            ]
            for label, key in zip(timing_labels, timing_keys)
        ],
        "widths": [0.48, 0.23, 0.29],
        "caption": "Steering scale: 0 = recipient action; 1 = donor action.\n22 selected states; descriptive state-bootstrap intervals. This is an action result, not task success.",
    }
    task_names = {
        "BananaInBowlTask": "banana / bowl",
        "MarkerInMugTask": "marker / mug",
        "MustardInLeftBinTask": "mustard / bin",
        "RubiksCubeTask": "Rubik's cube",
        "SmartphoneInBinTask": "phone / bin",
        "SpoonInMugTask": "spoon / mug",
    }
    rows = [
        [task_names[t], str(c["states"]), f"{c['correct']}/{c['swaps']}"]
        for t, c in sorted(grouped.items())
    ]
    rows.append(["total", "22", f"{sum(c['correct'] for c in grouped.values())}/440"])
    evidence["donors"] = {
        "headers": ["task", "saved states", "correct donor / swaps"],
        "rows": rows,
        "widths": [0.40, 0.21, 0.39],
        "caption": "Correct donor = its action is nearest to the intervened action; donor actions are never copied.\nThe 440 swaps are repeated measures within 22 selected states, not 440 independent states.",
    }
    example_dir = paths["mechanism"].parent / "SmartphoneInBinTask_seed_101"
    paths["example_summary"] = example_dir / "summary.json"
    paths["example_actions"] = example_dir / "actions.npz"
    example = json.loads(paths["example_summary"].read_text())
    recipient = example["recipient_seed"]
    donors = [example["donor_seed"], example["natural_control_seed"]]
    with np.load(paths["example_actions"]) as archive:
        original = archive[f"native_{recipient}"].astype(float)
        full_action_metrics = []
        for donor in donors:
            native = archive[f"native_{donor}"].astype(float)
            key = f"pair_{recipient}_from_{donor}"
            patched = archive[f"intervention_{key}"].astype(float)
            delta = native - original
            projection = float(np.sum((patched - original) * delta) / np.sum(delta**2))
            recorded = example["interventions"][key]
            assert np.isclose(
                projection, recorded["action_target_donor_projection"], atol=1e-6
            )
            assert recorded["nearest_native_action_seed"] == donor
            assert not recorded["executed"]
            full_action_metrics.append(
                {
                    "recipient_seed": recipient,
                    "donor_seed": donor,
                    "projection": projection,
                    "nearest_native_action_seed": recorded[
                        "nearest_native_action_seed"
                    ],
                    "original_distance": float(np.linalg.norm(delta)),
                    "after_insertion_distance": float(np.linalg.norm(patched - native)),
                    "distance_percent_of_original": float(
                        100 * np.linalg.norm(patched - native) / np.linalg.norm(delta)
                    ),
                }
            )
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.15), sharey=True)
    for ax, result, label in zip(
        axes, full_action_metrics, ["choose future A", "choose future B"]
    ):
        values = [100, result["distance_percent_of_original"]]
        ax.bar([0, 1], values, color=["#AAAAAA", "#3778A8"], width=0.55)
        for x, value in enumerate(values):
            ax.text(x, value + 3, f"{value:.0f}%", ha="center", fontsize=15)
        ax.set_title(label, fontsize=14)
        ax.set_xticks([0, 1], ["before insertion", "after insertion"], fontsize=12)
        ax.set_ylim(0, 119)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(alpha=0.13)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(
        "distance to chosen donor's action\n(original distance = 100%; lower is closer)",
        fontsize=11,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            figure_dir / f"donor_example.{ext}",
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.06,
        )
    plt.close(fig)
    evidence["donor_example"] = {
        "image": "figures/donor_example.png",
        "caption": "Distances use the full predicted action chunk, not task success. Only the future is inserted.\nAcross 22 selected states / 6 tasks, the chosen donor's action was nearest in 440/440 swaps.",
        "task": example["task"],
        "environment_seed": example["environment_seed"],
        "branch_step": example["branch_step"],
        "distance_definition": "100 * L2(patched action - donor action) / L2(original action - donor action), over all 32 steps and 8 raw model output coordinates; not physical distance or success probability",
        "full_action_metrics": full_action_metrics,
        "population": evidence["donors"],
    }
    cohort = raw["drawer"]["matched_complete_cohort"]
    selected = [
        ("native", "native policy"),
        ("drawer4", "selected action: 4 candidates"),
        ("drawer5", "selected action: 5 candidates"),
        ("drawer4_all", "selected future: 4 candidates + insertion"),
        ("random4_all", "random future: 4 candidates + insertion"),
    ]
    evidence["selection"] = {
        "headers": ["method", "full-task success"],
        "rows": [
            [
                label,
                f"{cohort['arms'][key]['successes']}/{cohort['arms'][key]['completed']}",
            ]
            for key, label in selected
        ],
        "widths": [0.73, 0.27],
        "caption": "Same drawer task and initial state; common 13-seed cohort.\nStopped after negative evidence, so counts are descriptive. Next we inspected the physical failure.",
    }
    physics = raw["physics"]["cases"]
    rows = []
    for key, label in [
        ("none", "unchanged bowl"),
        ("remove_bowl", "bowl removed"),
        ("seat_bowl", "bowl seated flat"),
    ]:
        cases = [c for c in physics if c["intervention"] == key]
        rows.append(
            [
                label,
                f"{sum(c['drawer_closed'] for c in cases)}/{len(cases)}",
                f"{sum(c['task_success'] for c in cases)}/{len(cases)}",
            ]
        )
    evidence["physics"] = {
        "headers": ["bowl state", "drawer closes", "full-task success"],
        "rows": rows,
        "widths": [0.46, 0.27, 0.27],
        "caption": "In the prior campaign, 60/60 failed rollouts had the bowl inside but the drawer open.\nThese two exact-replay cases are privileged simulator diagnostics, not policy improvements.",
    }
    pilot = raw["recovery"]["pilot"]
    methods = [
        ("native", "native policy"),
        ("hold_gripper", "hold gripper closed"),
        ("deeper_hold", "hold + move deeper"),
        ("future_self", "self-future control"),
        ("future_placement", "edited future"),
    ]
    evidence["recovery"] = {
        "headers": ["one-chunk intervention", "all four runs", "follow-up subset"],
        "rows": [
            [
                label,
                f"{pilot['totals'][key]['successes']}/{pilot['totals'][key]['completed']}",
                f"{pilot['stages']['followup'][key]['successes']}/{pilot['stages']['followup'][key]['completed']}",
            ]
            for key, label in methods
        ],
        "widths": [0.47, 0.25, 0.28],
        "caption": "Full-task success on four previously failed trajectories from one task/state; 20 continuations total.\nThe two follow-up cases are included in the four. Direct hold recovers 2/4; future edit fails both follow-ups.",
    }
    (output_dir / "quantitative-evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )
    (output_dir / "result-sources.json").write_text(
        json.dumps(
            {
                k: {
                    "path": str(p.relative_to(ROOT)),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
                for k, p in paths.items()
            },
            indent=2,
        )
        + "\n"
    )
    return evidence


def caption(slide, text):
    shape = slide.shapes.add_textbox(
        Inches(0.44), Inches(4.85), Inches(9.12), Inches(0.62)
    )
    frame = shape.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        for run in p.runs:
            run.font.name = "Arial"
            run.font.size = Pt(12)
            run.font.color.rgb = RGBColor(80, 80, 80)


def add_evidence(slide, evidence, output_dir):
    body = slide.placeholders[1]
    body.left, body.top = Inches(0.34), Inches(1.26)
    body.width, body.height = Inches(9.32), Inches(0.55)
    if "image" in evidence:
        path = output_dir / evidence["image"]
        iw, ih = Image.open(path).size
        factor = min(9.12 / iw, 2.95 / ih)
        width, height = iw * factor, ih * factor
        slide.shapes.add_picture(
            str(path),
            Inches(0.44 + (9.12 - width) / 2),
            Inches(1.82 + (2.95 - height) / 2),
            width=Inches(width),
            height=Inches(height),
        )
    else:
        rows = [evidence["headers"], *evidence["rows"]]
        table = slide.shapes.add_table(
            len(rows),
            len(rows[0]),
            Inches(0.44),
            Inches(1.88),
            Inches(9.12),
            Inches(2.83),
        ).table
        for col, width in zip(table.columns, evidence["widths"]):
            col.width = Inches(9.12 * width)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.text = value
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
                cell.margin_left, cell.margin_right = Inches(0.08), Inches(0.04)
                cell.margin_top = cell.margin_bottom = Inches(0.025)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                for p in cell.text_frame.paragraphs:
                    p.space_after = Pt(0)
                    for run in p.runs:
                        run.font.name = "Arial"
                        run.font.size = Pt(15 if len(rows) > 7 else 16)
                        run.font.bold = i == 0
                        run.font.color.rgb = RGBColor(0, 0, 0)
                for edge in ("lnL", "lnR", "lnT", "lnB"):
                    line = OxmlElement(f"a:{edge}")
                    line.set("w", "6350")
                    fill = OxmlElement("a:solidFill")
                    color = OxmlElement("a:srgbClr")
                    color.set("val", "808080")
                    fill.append(color)
                    line.append(fill)
                    cell._tc.get_or_add_tcPr().append(line)
    caption(slide, evidence["caption"])


def bullet_text(shape, texts, paragraph_style):
    """Keep the reference slide's ordinary body paragraph formatting."""
    frame = shape.text_frame
    frame.clear()
    for i, value in enumerate(texts):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph._p.insert(0, deepcopy(paragraph_style))
        paragraph.text = value


def simplify(input_dir: Path, template: Path, output_dir: Path):
    original = input_dir / "imagined-futures-mentor-update-2026-12-22.pptx"
    deck = Presentation(template)
    paragraph_style = deepcopy(
        deck.slides[1].placeholders[1].text_frame.paragraphs[0]._p.pPr
    )
    for slide_id in list(deck.slides._sldIdLst):
        deck.part.drop_rel(slide_id.rId)
        deck.slides._sldIdLst.remove(slide_id)
    for extension in list(
        deck._element.findall(
            "{http://schemas.openxmlformats.org/presentationml/2006/main}extLst"
        )
    ):
        deck._element.remove(extension)
    deck.core_properties.title = "Imagined futures — key results"
    deck.core_properties.author = "Nicole Ma and Harsh Singh"
    deck.core_properties.subject = "Short mentor update with quantitative evidence"
    deck.core_properties.comments = ""
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence = prepare_evidence(output_dir)
    notes, manifest = [], []
    for i, spec in enumerate(SLIDES):
        slide = deck.slides.add_slide(deck.slide_layouts[0 if i == 0 else 2])
        slide.shapes.title.text = spec["title"]
        if i == 0:
            slide.placeholders[1].text = spec["bullets"][0]
        else:
            bullet_text(slide.placeholders[1], spec["bullets"], paragraph_style)
        if spec.get("evidence"):
            add_evidence(slide, evidence[spec["evidence"]], output_dir)
        note = spec["notes"]
        if spec["sources"]:
            note += "\n\nSources:\n" + "\n".join(spec["sources"])
        slide.notes_slide.notes_text_frame.text = note
        notes.append(f"SLIDE {i + 1}: {spec['title']}\n{note}")
        manifest.append({"slide": i + 1, **spec})
    filename = "imagined-futures-mentor-update-key-results.pptx"
    deck.save(output_dir / filename)
    (output_dir / "speaker-notes.txt").write_text("\n\n".join(notes) + "\n")
    (output_dir / "slide-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    provenance = {
        "reference": "singhh5050/human1m-annotation-value-experiments/documents/meetings/2026-11-16/presentation.source.pptx",
        "reference_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        "original_presentation_sha256": hashlib.sha256(
            original.read_bytes()
        ).hexdigest(),
        "changes": "Nine default-layout slides: layer figure with intervals, timing table, real two-donor distance comparison with 440-swap aggregate, task-success comparison, physics control, recovery counts, and possible explanations for the capability gap. Scientific detail and sources remain in notes; no appendix.",
    }
    (output_dir / "style-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(output_dir / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    simplify(
        args.input_dir.resolve(), args.template.resolve(), args.output_dir.resolve()
    )
