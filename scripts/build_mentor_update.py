#!/usr/bin/env python3
"""Build a source-linked mentor deck from completed, archived experiments.

CPU-only. Requires python-pptx, matplotlib, numpy, Pillow, and imageio-ffmpeg.
Rendering to PDF is a separate LibreOffice step so the PDF is checked against
the actual PPTX.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
INK, GRAY, BLUE, GREEN, ORANGE = "171717", "606060", "3778A8", "33846B", "BC773C"
HF = "https://huggingface.co/datasets/nicolesplaining/imagined-future-capability-20261219"
GIT = "https://github.com/nicolesplaining/imagined-future/blob/44ff90b"
SOURCES = {
    "paper": "paper/main.tex",
    "mechanism": "results/cosmos3_mechanism_v1/aggregate_summary.json",
    "views": "results/cosmos3_viewfactor_v1/aggregate_summary.json",
    "selection": "results/cosmos3_selection_v1/aggregate_combined.json",
    "capability": "results/capability_20261219/campaign_results.json",
    "difficulty": "results/difficulty_20261219/difficulty_results.json",
    "refinement": "results/difficulty_20261219/refinement_followup/refinement_results.json",
    "drawer": "results/drawer_goal_20261220/drawer_goal_results.json",
    "recovery": "results/contact_pilot_20261221/findings.json",
    "placement": "results/contact_pilot_20261221/archived_placement_report.json",
    "physics": "results/contact_pilot_20261221/contact_control_report.json",
    "paused": "results/release_pilot_20261221/paused_state.json",
}


def read(key):
    return json.loads((ROOT / SOURCES[key]).read_text())


def source_url(key):
    if key in {"paper", "mechanism", "views", "selection"}:
        return f"{GIT}/{SOURCES[key]}"
    if key in {"recovery", "placement", "physics"}:
        return f"{HF}/blob/c08a9f313699c20202563769842ee85a58365cb9/{SOURCES[key].split('/', 1)[1]}"
    return f"{HF}/tree/main"


class Deck:
    def __init__(self, output: Path):
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.figures = output / "figures"
        self.figures.mkdir(exist_ok=True)
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(10), Inches(5.625)
        self.prs.core_properties.title = (
            "Imagined futures — mentor update, 22 December 2026"
        )
        self.prs.core_properties.author = "Nicole Ma and Harsh Singh"
        self.prs.core_properties.subject = (
            "Mechanistic follow-ups and targeted capability experiments"
        )
        self.notes = []
        self.manifest = []
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 12,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#BBBBBB",
                "axes.labelcolor": "#444444",
                "xtick.color": "#555555",
                "ytick.color": "#444444",
                "savefig.facecolor": "white",
                "axes.facecolor": "white",
                "pdf.fonttype": 42,
            }
        )

    def text(
        self,
        s,
        text,
        x,
        y,
        w,
        h,
        size=18,
        color=GRAY,
        bold=False,
        align=None,
        link=None,
    ):
        sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = sh.text_frame
        tf.clear()
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0)
        tf.margin_top = tf.margin_bottom = Inches(0.015)
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(7)
            if align is not None:
                p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.name, r.font.size, r.font.bold = "Arial", Pt(size), bold
            r.font.color.rgb = RGBColor.from_string(color)
            if link:
                r.hyperlink.address = link
        return sh

    def line(self, s, x1, y1, x2, y2, color="C9C9C9", width=0.7):
        sh = s.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
        )
        sh.line.color.rgb = RGBColor.from_string(color)
        sh.line.width = Pt(width)
        return sh

    def slide(self, title, subtitle="", source=None, note="", backup=False, foot=""):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.text(s, title, 0.4, 0.32, 9.15, 0.58, 27, INK)
        if subtitle:
            self.text(s, subtitle, 0.42, 1.02, 9.1, 0.55, 15)
        keys = (
            [] if source is None else ([source] if isinstance(source, str) else source)
        )
        source_text = "sources" if len(keys) > 1 else "source"
        if keys:
            self.text(
                s, source_text, 0.42, 5.29, 0.7, 0.2, 9, GRAY, link=source_url(keys[0])
            )
        if foot:
            self.text(
                s, foot, 1.05 if keys else 0.42, 5.27, 8.2 if keys else 8.8, 0.28, 9.5
            )
        self.text(
            s,
            ("B · " if backup else "") + str(len(self.prs.slides)),
            9.03,
            5.29,
            0.52,
            0.21,
            9,
            GRAY,
            align=PP_ALIGN.RIGHT,
        )
        full_note = note + (
            "\n\nSources:\n" + "\n".join(f"{SOURCES[k]}\n{source_url(k)}" for k in keys)
            if keys
            else ""
        )
        s.notes_slide.notes_text_frame.text = full_note
        self.notes.append(
            {
                "slide": len(self.prs.slides),
                "title": title,
                "backup": backup,
                "notes": full_note,
            }
        )
        self.manifest.append(
            {
                "slide": len(self.prs.slides),
                "title": title,
                "sources": keys,
                "backup": backup,
            }
        )
        return s

    def picture(self, s, path, x, y, w, h):
        from PIL import Image

        iw, ih = Image.open(path).size
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        return s.shapes.add_picture(
            str(path),
            Inches(x + (w - pw) / 2),
            Inches(y + (h - ph) / 2),
            width=Inches(pw),
            height=Inches(ph),
        )

    def table(
        self, s, headers, rows, x=0.45, y=1.55, w=9.05, row_h=0.49, widths=None, size=15
    ):
        ncol = len(headers)
        tbl = s.shapes.add_table(
            len(rows) + 1,
            ncol,
            Inches(x),
            Inches(y),
            Inches(w),
            Inches(row_h * (len(rows) + 1)),
        ).table
        widths = widths or [1 / ncol] * ncol
        for j, width in enumerate(widths):
            tbl.columns[j].width = Inches(w * width)
        for i, row in enumerate([headers, *rows]):
            for j, value in enumerate(row):
                c = tbl.cell(i, j)
                c.text = str(value)
                c.fill.solid()
                c.fill.fore_color.rgb = RGBColor.from_string(
                    "F3F3F3" if i == 0 else "FFFFFF"
                )
                c.margin_left, c.margin_right = Inches(0.09), Inches(0.06)
                c.margin_top = c.margin_bottom = Inches(0.035)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                for p in c.text_frame.paragraphs:
                    p.space_after = Pt(0)
                    for r in p.runs:
                        r.font.name = "Arial"
                        r.font.size = Pt(size)
                        r.font.bold = i == 0
                        r.font.color.rgb = RGBColor.from_string(INK if i == 0 else GRAY)
        return tbl

    def savefig(self, fig, name):
        fig.savefig(
            self.figures / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08
        )
        fig.savefig(self.figures / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        return self.figures / f"{name}.png"

    def bars(
        self,
        name,
        labels,
        values,
        intervals=None,
        colors=None,
        ylim=None,
        ylabel="",
        figsize=(7.3, 3.5),
    ):
        fig, ax = plt.subplots(figsize=figsize)
        colors = colors or ["#" + BLUE] * len(values)
        xs = np.arange(len(values))
        ax.bar(xs, values, color=colors, width=0.55, zorder=3)
        if intervals:
            errors = np.array(
                [
                    [v - lo for v, (lo, hi) in zip(values, intervals)],
                    [hi - v for v, (lo, hi) in zip(values, intervals)],
                ]
            )
            ax.errorbar(
                xs,
                values,
                yerr=errors,
                fmt="none",
                ecolor="#333333",
                capsize=4,
                lw=1.2,
                zorder=4,
            )
        ax.set_xticks(xs, labels)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.yaxis.grid(True, alpha=0.18, zorder=0)
        for x, v in zip(xs, values):
            upper = intervals[x][1] if intervals else v
            ax.text(
                x,
                max(0, upper) + 0.025 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                f"{v:.3f}",
                ha="center",
                fontsize=11,
            )
        return self.savefig(fig, name)

    def finish(self):
        path = self.output / "imagined-futures-mentor-update-2026-12-22.pptx"
        self.prs.save(path)
        (self.output / "speaker-notes.txt").write_text(
            "\n\n".join(
                f"SLIDE {n['slide']}: {n['title']}\n{n['notes']}" for n in self.notes
            )
            + "\n"
        )
        (self.output / "slide-manifest.json").write_text(
            json.dumps(self.manifest, indent=2) + "\n"
        )
        evidence = {
            key: {
                "path": path,
                "sha256": hashlib.sha256((ROOT / path).read_bytes()).hexdigest(),
            }
            for key, path in SOURCES.items()
        }
        (self.output / "source-provenance.json").write_text(
            json.dumps(evidence, indent=2) + "\n"
        )
        print(path)


def build(output):
    d = Deck(output)
    m = read("mechanism")["metrics"]
    cap = read("capability")["studies"]
    note22 = "These are 22 previously selected saved states across six RoboLab tasks, not a new random-state population. State bootstrap intervals are descriptive 95% intervals; states share tasks. Within-state donor swaps are repeated measures. The post-paper mechanism suite is from November 2026."

    s = d.slide(
        "updates 12/22",
        note="Mentor update on work since the NeurIPS workshop paper. The first part presents the strongest mechanistic follow-ups; the second connects them to closed-loop outcomes and a targeted recovery pilot. No experiments were resumed to prepare this deck.",
    )
    d.text(
        s, "imagined futures: mechanism and capability", 0.43, 1.55, 9.1, 1.1, 31, INK
    )
    d.text(s, "nicole + harsh", 0.45, 3.0, 8.5, 0.5, 21)
    d.text(s, "Cosmos 3 / RoboLab  ·  Cosmos Policy / LIBERO", 0.45, 4.35, 8.8, 0.4, 16)

    s = d.slide(
        "where the paper left us",
        source="paper",
        note="The paper established directional immediate-action and endpoint steering. In Cosmos 3, replacing future-token K/V removed 83–88% of steering. These are the old results, not new contributions. The donor action itself was never inserted. Projection is a directional statistic, not a probability or percent task success. Sameer's follow-ups asked for one-time insertion, layer localization, alternative donors, and better-future selection with direct-action comparisons.",
    )
    d.text(s, "the paper", 0.45, 1.32, 4.2, 0.35, 18, INK, True)
    d.text(
        s,
        "Donor futures redirect immediate actions and executed endpoints.\nFuture-token K/V carries most of the Cosmos 3 effect.",
        0.45,
        1.85,
        4.25,
        2.0,
        20,
    )
    d.text(s, "the follow-up questions", 5.1, 1.32, 4.4, 0.35, 18, INK, True)
    d.text(
        s,
        "When does a future matter?\nWhere is its influence carried?\nCan that control help complete a task?",
        5.1,
        1.85,
        4.35,
        2.25,
        20,
    )
    d.text(
        s,
        "Goal: connect an identifiable mechanism to a useful intervention.",
        0.45,
        4.55,
        9.0,
        0.4,
        18,
        INK,
    )

    s = d.slide(
        "three advances since the paper",
        source=["mechanism", "selection", "recovery"],
        note="The cleanest evidence is mechanistic. There is additional retrospective closed-loop transfer evidence, and the drawer investigation provides a causal physical diagnosis plus a small conditional recovery pilot. The presentation does not claim a general success improvement from ranking or inserting futures.",
    )
    for y, title, body in [
        (
            1.35,
            "1. stronger causal localization",
            "One-time insertion, all-pair donor tests, layer groups, and third-run K/V.",
        ),
        (
            2.55,
            "2. behavior beyond one chunk",
            "Donor routes transfer; closed-loop outcomes can also move toward the donor.",
        ),
        (
            3.75,
            "3. a targeted recovery example",
            "A concrete drawer obstruction diagnosis motivates a brief grasp-hold intervention.",
        ),
    ]:
        d.text(s, title, 0.45, y, 9, 0.4, 21, INK)
        d.text(s, body, 0.45, y + 0.47, 9, 0.57, 17)

    keys = [f"state_insert_step_{i}_action" for i in range(4)]
    fig, ax = plt.subplots(figsize=(7.3, 3.45))
    vals = [m[k]["mean"] for k in keys]
    ax.errorbar(
        range(4),
        vals,
        yerr=[
            [m[k]["mean"] - m[k]["lower"] for k in keys],
            [m[k]["upper"] - m[k]["mean"] for k in keys],
        ],
        marker="o",
        ms=8,
        capsize=5,
        lw=2.4,
        color="#" + BLUE,
    )
    ax.axhline(
        m["predicted_donor_action"]["mean"],
        ls="--",
        color="#999999",
        lw=1.2,
        label="enforced at all four calls: 0.987",
    )
    ax.set(
        xticks=range(4),
        xticklabels=["call 0\nearly", "call 1", "call 2", "call 3\nlate"],
        ylim=(0, 1.2),
        ylabel="action donor projection",
    )
    for i, v in enumerate(vals):
        ax.text(i, v + 0.09, f"{v:.3f}", ha="center", color="#" + BLUE)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.yaxis.grid(alpha=0.16)
    f = d.savefig(fig, "one_time_insertion")
    s = d.slide(
        "one late insertion nearly recovers donor steering",
        "Insert the donor’s recorded noisy future at one matching sampler call.",
        "mechanism",
        note22
        + "\nThis is native-state insertion, not the stronger clean-target clamp. At the active call, future coordinates are replaced with the donor's recorded noisy state; the returned future velocity is adjusted to preserve that call's model clean estimate at the sampler boundary. All other calls are native. It is therefore still an intervention, not a proof about naturally occurring variation. Only the early call-0 condition was physically executed in this suite: endpoint projection 0.339 [0.163,0.522]. Later-call claims here concern predicted actions.",
        foot="22 selected states / 6 tasks · mean and state-bootstrap 95% interval",
    )
    d.picture(s, f, 0.65, 1.68, 7.0, 3.4)
    d.text(s, "0.981", 7.7, 2.1, 1.7, 0.7, 34, BLUE)
    d.text(s, "late insertion\n[0.969, 0.991]", 7.7, 2.9, 1.8, 0.9, 16)
    d.text(s, "0 = recipient\n1 = donor", 7.7, 4.05, 1.8, 0.75, 15, INK)

    s = d.slide(
        "the action follows whichever future we insert",
        "Five native branches per state; test every ordered donor–recipient pair.",
        "mechanism",
        note22
        + "\nAll 20 ordered swaps per state identified the correct nearest native action (440/440 swaps across 22 states). Average target projection 0.981 [0.970,0.990]; reciprocal-direction projection 0.993 [0.976,1.009]. The 440 swaps are not 440 independent states. This broadens orientation and donor coverage within the selected population, not generalization to arbitrary states. No donor action coordinates are copied.",
        foot="440 nested swaps · 22 physical states · action outputs, not task-success counts",
    )
    d.table(
        s,
        ["recipient ↓ / donor →", "A", "B", "C", "D", "E"],
        [[r, *["—" if r == c else "22/22" for c in "ABCDE"]] for r in "ABCDE"],
        y=1.75,
        w=6.15,
        row_h=0.48,
        widths=[0.30, 0.14, 0.14, 0.14, 0.14, 0.14],
        size=13,
    )
    d.text(s, "440 / 440", 6.95, 1.95, 2.6, 0.65, 31, BLUE)
    d.text(s, "correct donor\nidentified", 6.95, 2.72, 2.5, 0.8, 20, INK)
    d.text(s, "mean target\nprojection: 0.981", 6.95, 3.75, 2.5, 0.85, 17)

    keys = [
        "kv_loss_layers_00_11",
        "kv_loss_layers_12_23",
        "kv_loss_layers_24_35",
        "kv_loss_layer_16",
        "kv_loss_all_layers",
    ]
    f = d.bars(
        "layer_localization",
        ["layers\n0–11", "layers\n12–23", "layers\n24–35", "layer 16\nonly", "all 36"],
        [m[k]["mean"] for k in keys],
        [(m[k]["lower"], m[k]["upper"]) for k in keys],
        colors=["#BBBBBB", "#" + BLUE, "#9BB8CB", "#" + GREEN, "#777777"],
        ylim=(0, 1.03),
        ylabel="drop in donor projection",
    )
    s = d.slide(
        "the largest layer-group effect is in the middle",
        "Restore recipient future K/V while keeping the donor future inserted.",
        "mechanism",
        note22
        + "\nBaseline action projection is 0.987. Replacing layers 12–23 reduces it by 0.658; replacing layer 16 alone reduces it by 0.360. Layer 16 was chosen on excluded calibration tasks before this population suite. All 36 layers remove 0.866. These are overlapping interventions; their effects must not be added or interpreted as disjoint shares of a circuit. Localization remains at layers/interfaces rather than interpretable heads or features.",
        foot="22 selected states · paired drops with state-bootstrap 95% intervals · effects are not additive",
    )
    d.picture(s, f, 0.7, 1.58, 8.6, 3.5)

    keys = ["kv_loss_keys_only", "kv_loss_values_only", "kv_loss_all_layers"]
    f = d.bars(
        "key_value_components",
        ["keys", "values", "keys + values"],
        [m[k]["mean"] for k in keys],
        [(m[k]["lower"], m[k]["upper"]) for k in keys],
        colors=["#B8C9D4", "#" + BLUE, "#777777"],
        ylim=(0, 1.02),
        ylabel="drop in donor projection",
        figsize=(4.3, 3.25),
    )
    s = d.slide(
        "the content of future values matters",
        "Component tests and a third-run replacement sharpen the pathway result.",
        "mechanism",
        note22
        + "\nValues-only restoration removes 0.711 projection units, versus 0.132 for keys-only; this is sensitivity to intervention, not a complete semantic decomposition. A stronger mismatch control keeps donor B's future enforced but inserts future K/V from a third native branch C. The action then points toward C: own-target projection 0.942 [0.897,0.982], C is the nearest native action in 22/22 states. This supports content-specific redirection beyond generic disruption. It does not establish object-consequence reasoning.",
        foot="22 states · values/keys are intervention contrasts, not independent causal fractions",
    )
    d.picture(s, f, 0.5, 1.75, 4.7, 3.25)
    d.text(s, "third-run K/V control", 5.65, 1.8, 3.85, 0.4, 20, INK)
    d.text(s, "future from B + K/V from C", 5.65, 2.42, 3.85, 0.5, 17)
    d.text(s, "→ action moves toward C", 5.65, 3.0, 3.85, 0.55, 20, BLUE)
    d.text(
        s,
        "C identified in 22/22 states\nprojection onto C: 0.942",
        5.65,
        3.87,
        3.85,
        0.85,
        18,
    )

    counts = [
        22,
        round(m["predicted_donor_scrambled_top1_donor"]["mean"] * 22),
        round(m["predicted_donor_reversed_top1_donor"]["mean"] * 22),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 3.25))
    ax.bar(range(3), counts, color=["#" + BLUE, "#9FB9CA", "#BBBBBB"], width=0.55)
    ax.set(
        xticks=range(3),
        xticklabels=["original order", "scrambled", "reversed"],
        ylim=(0, 26),
        ylabel="correct donor identified (of 22)",
        yticks=[0, 5, 10, 15, 20],
    )
    for i, n in enumerate(counts):
        ax.text(i, n + 0.7, f"{n}/22", ha="center", fontsize=15)
    ax.yaxis.grid(alpha=0.16)
    f = d.savefig(fig, "temporal_order")
    s = d.slide(
        "temporal order changes donor specificity",
        "Scrambling or reversing the future weakens correct-donor identification.",
        "mechanism",
        note22
        + "\nThe temporal transformation permutes future latent frames, retaining their per-frame content but changing order; frame 0 remains fixed. Scrambling identifies the donor in 14/22 states and reversal in 5/22, versus 22/22 for the original donor. Directional projection remains 0.776 and 0.620 respectively, showing why projection alone is not a donor-identification test. These altered futures are not validated as realistic or on-distribution, and do not isolate a semantic object variable.",
        foot="Latent-frame transformations · realism is not established · no planning claim",
    )
    d.picture(s, f, 0.5, 1.6, 6.9, 3.5)
    d.text(s, "Projection alone\ncan look strong.", 7.45, 2.05, 2.1, 0.9, 20, INK)
    d.text(
        s,
        "Reversed future:\n0.620 projection,\n5/22 correct donors.",
        7.45,
        3.25,
        2.1,
        1.2,
        16,
    )

    s = d.slide(
        "route steering extends into closed-loop behavior",
        "Follow the inserted action with native replanning through task completion.",
        "selection",
        note22
        + "\nRetrospective analysis of 22 saved states and six candidates per state, two continuation seeds per candidate/condition. A second process block is available for 14 of the same states; blocks are averaged within state before resampling. For source and recipient branches that both always succeeded in their sampled continuations, path projection is 0.985 [0.974,0.995] across 14 states, and inserted success averages 92.5% [85.0,98.2]. Same-success is not matching final object pose. For discordant source/recipient success rates, normalized movement toward the source success rate averages 0.612 [0.429,0.789] across 14 states. This is a retrospective transfer metric, not a 61-point gain or a deployable oracle selector; same seeds/outcomes define subgroups, and rendering variation limits interpretation.",
        foot="Retrospective subgroups · 14 states per analysis · same success label ≠ matched final object state",
    )
    d.text(s, "when both native branches succeed", 0.5, 1.7, 4.45, 0.6, 18, INK, True)
    d.text(s, "0.985", 0.5, 2.55, 4.1, 0.75, 38, BLUE)
    d.text(
        s, "action projection toward source\n[0.974, 0.995]", 0.5, 3.37, 4.25, 0.9, 17
    )
    d.text(s, "Inserted continuations: 92.5% success.", 0.5, 4.5, 4.35, 0.55, 16)
    d.text(s, "when native outcomes differ", 5.3, 1.7, 4.2, 0.6, 18, INK, True)
    d.text(s, "0.612", 5.3, 2.55, 4.0, 0.75, 38, GREEN)
    d.text(
        s,
        "normalized movement toward the\nsource’s success rate [0.429, 0.789]",
        5.3,
        3.37,
        4.2,
        0.9,
        17,
    )
    d.text(
        s, "Evidence of outcome transfer; no selector gain.", 5.3, 4.5, 4.2, 0.55, 16
    )

    s = d.slide(
        "capability tests separate selection from transfer",
        source=["selection", "capability"],
        note="At a common state, generate multiple future/action pairs and rank futures before observing their executed outcomes. Compare selected action execution, selected-future insertion, random selection/insertion, and self-clamp controls. Match sampling budget where possible; report inference and physical steps separately. In the older goal-image-latent-distance selector, selected direct success was 63.6%, uniform candidate average 64.8%, difference −1.1 percentage points [−8.5,+5.3] across 22 states. New December campaigns tested learned values, visual rankings, future/action search, refinement, and pathway controls. They do not demonstrate a robust general advantage of selected-future insertion over direct execution and random/self controls.",
    )
    d.text(
        s,
        "same state → candidate future/action pairs → fixed ranker",
        0.5,
        1.35,
        9,
        0.5,
        20,
        INK,
    )
    d.line(s, 0.55, 2.03, 9.4, 2.03)
    for x, title, body in [
        (
            0.55,
            "execute selected action",
            "Tests whether selection finds\na better continuation.",
        ),
        (
            5.15,
            "insert selected future",
            "Tests whether future-based\ncontrol preserves the benefit.",
        ),
    ]:
        d.text(s, title, x, 2.35, 4.25, 0.5, 21, INK)
        d.text(s, body, x, 3.02, 4.25, 1.0, 18)
    d.text(
        s,
        "Controls: random candidate, random future, self clamp, matched compute.",
        0.5,
        4.25,
        9,
        0.5,
        17,
    )
    d.text(
        s,
        "Current boundary: no reliable overall success advantage from future ranking.",
        0.5,
        4.85,
        9,
        0.35,
        15,
        GRAY,
    )

    difficulty = read("difficulty")["conditions"]
    s = d.slide(
        "we found a reproducibly difficult drawer condition",
        "Select states using native rollouts, then evaluate on fresh seeds.",
        ["difficulty", "recovery"],
        note="The frozen rule required 2–5 native successes in 8 screening seeds and 1–3 in 4 independent confirmation seeds, with no treatment outcomes used for state selection. Fresh method comparison used 12 paired seeds per selected condition, seven arms each (168 complete episodes across two states). On task3/init43, native succeeded 4/12; on task8/init42 it succeeded 7/12. Seeds are Monte Carlo replicates of one physical condition, not new tasks. The drawer failure is useful because it is reproducible and has headroom. A separate eight-seed refinement follow-up had native 2/8 but did not establish a refinement advantage over equal-compute controls.",
        foot="Cosmos Policy / LIBERO · one selected initial state per task · fresh evaluation seeds",
    )
    d.text(
        s,
        "put the black bowl in the bottom\ndrawer of the cabinet and close it",
        0.5,
        1.75,
        5.2,
        1.0,
        21,
        INK,
    )
    d.text(s, "4 / 12", 0.5, 3.0, 4.3, 0.8, 38, BLUE)
    d.text(s, "native successes on fresh seeds", 0.5, 3.85, 4.7, 0.5, 18)
    d.text(
        s,
        "Task completion requires both bowl-in and drawer-closed.",
        0.5,
        4.55,
        4.9,
        0.55,
        16,
    )
    sh = s.shapes.add_picture(
        str(ROOT / "results/contact_pilot_20261221/failure_success_contact_views.png"),
        Inches(5.65),
        Inches(2.0),
        width=Inches(3.9),
        height=Inches(1.95),
    )
    sh.crop_left = 0.5
    sh.crop_top = 24 / 1120
    sh.crop_bottom = 840 / 1120
    d.text(s, "archived example: successful placement", 5.65, 4.12, 3.9, 0.4, 13)

    placement = read("placement")["records"]
    fig, ax = plt.subplots(figsize=(5.9, 3.3))
    for flag, color, label in [
        (False, ORANGE, "failed (60)"),
        (True, GREEN, "succeeded (35)"),
    ]:
        rr = [r for r in placement if r["success"] == flag]
        ax.scatter(
            [r["placement_tilt_degrees"] for r in rr],
            [r["final_drawer_gap_mm"] for r in rr],
            s=30,
            alpha=0.65,
            color="#" + color,
            label=label,
        )
    ax.set(
        xlabel="bowl tilt after placement (degrees)",
        ylabel="final drawer gap (mm)",
        xlim=(-1, 42),
        ylim=(-4, 76),
    )
    ax.legend(frameon=False, fontsize=11)
    ax.grid(alpha=0.13)
    f = d.savefig(fig, "drawer_obstruction_association")
    s = d.slide(
        "drawer failures share a physical obstruction",
        "The bowl is inside, but a tilted placement can prevent closure.",
        ["recovery", "placement"],
        note="All 60 failed episodes in the 95-completed-episode drawer campaign have bowl-inside true and drawer-closed false. Final drawer gaps range 26.24–69.50 mm, median 55.35 mm. Tilt measured at query11 (before the main push) has failure median 24.18 degrees and success median near zero; distributions overlap. These 95 episodes include multiple arms and seeds from one condition and are not independent population samples. The scatter is association; causal support comes from exact replay and privileged state edits on the next slide. Contact logs show the tilted bowl touches the drawer and cabinet while the robot continues pushing.",
        foot="95 archived rollouts from one condition · descriptive association, with shared seeds across methods",
    )
    d.picture(s, f, 0.45, 1.7, 6.5, 3.35)
    d.text(s, "60 / 60", 7.25, 1.95, 2.1, 0.65, 31, ORANGE)
    d.text(s, "failures already\nhave bowl-inside", 7.25, 2.7, 2.1, 0.9, 18)
    d.text(s, "55 mm", 7.25, 3.85, 2.1, 0.5, 25, INK)
    d.text(s, "median remaining gap", 7.25, 4.45, 2.1, 0.5, 15)

    fig, ax = plt.subplots(figsize=(5.5, 3.25))
    base = ROOT / "results/contact_pilot_20261221"
    for folder, label, color in [
        ("contact_replay/seed5003_none", "unchanged bowl", ORANGE),
        ("physics_controls/seed5003_remove_bowl", "remove bowl", "888888"),
        ("physics_controls/seed5003_seat_bowl", "seat bowl flat", GREEN),
    ]:
        rr = json.loads((base / folder / "contacts.json").read_text())["records"]
        ax.plot(
            [r["step"] for r in rr],
            [max(0, -r["drawer_qpos"] * 1000) for r in rr],
            lw=2,
            label=label,
            color="#" + color,
        )
    ax.axvline(224, color="#999999", ls=":", lw=1)
    ax.set(
        xlabel="executed action step",
        ylabel="drawer opening (mm)",
        xlim=(210, 520),
        ylim=(-4, 170),
    )
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    f = d.savefig(fig, "same_push_physics_control")
    s = d.slide(
        "seating the bowl makes the same push succeed",
        "Replay identical recorded actions; change only the bowl’s simulator state.",
        ["physics", "recovery"],
        note="Two failed native cases (5003,5011) were replayed exactly. Before intervention, replayed drawer trajectories match the archive with zero error. At step224, either leave the bowl unchanged, remove it from the drawer, or seat it flat/deeper. The unchanged replay stays open in 2/2. Removal lets the same push close in 2/2, but task success is false because the bowl is outside. Seating lets the same push close and finish the full task in 2/2. These privileged simulator edits identify an obstruction and are not policy capability results. Left chart is representative seed5003; right table reports both cases.",
        foot="Privileged causal diagnosis only · two archived failures · not counted as policy improvements",
    )
    d.picture(s, f, 0.45, 1.65, 5.55, 3.45)
    d.table(
        s,
        ["bowl state", "closed", "success"],
        [
            ["unchanged", "0/2", "0/2"],
            ["removed", "2/2", "0/2"],
            ["seated flat", "2/2", "2/2"],
        ],
        x=6.05,
        y=2.0,
        w=3.45,
        row_h=0.58,
        widths=[0.48, 0.26, 0.26],
        size=13,
    )
    d.text(
        s,
        "Placement is a causal\nbottleneck in these failures.",
        6.1,
        4.55,
        3.3,
        0.6,
        16,
        INK,
    )

    rows = [
        ["native", "0/4", "—"],
        ["hold gripper", "2/4", "1/2"],
        ["deeper + hold", "2/4", "1/2"],
        ["self-future control", "0/4", "0/2"],
        ["future-proprio edit", "1/4", "0/2"],
    ]
    s = d.slide(
        "a brief grasp hold rescues two selected failures",
        "Intervene for one 16-action chunk, then return to the native policy.",
        "recovery",
        note="20 completed full continuations: five arms on four previously failed native trajectories from task3/init43. The native prefix is identical to step144; the 16-action intervention is followed by native control up to the original total520-action budget. Direct hold closes the gripper for that chunk; deeper+hold adds inward action. The future edit changes only future proprio finger coordinates and the y target (+25mm), with future images unchanged, during all five solver evaluations of one query. Hold/deeper each rescue seeds5051 and5099 (2/4, including1/2 followup). Future edit rescues5051 only (1/4,0/2 followup). Intended inward endpoint movement was absent, so this is not a verified future-placement control mechanism. Four native replay branches reproduce exact actions and goal snapshots; payload audit passed389queries and8future patches. Adaptive screening and known-failure enrollment forbid treating these fractions as population improvements.",
        foot="Four previously failed trajectories / one initial state · conditional pilot · 20 complete continuations",
    )
    d.table(
        s,
        ["one-chunk intervention", "full-task recovery", "follow-up only"],
        rows,
        y=1.65,
        w=8.9,
        row_h=0.48,
        widths=[0.48, 0.26, 0.26],
        size=16,
    )
    d.text(
        s,
        "The positive capability result is direct grasp-hold recovery. Future-edit benefit is unreplicated.",
        0.5,
        4.76,
        9,
        0.4,
        15,
        INK,
    )

    s = d.slide(
        "example: changing release changes the placement",
        "Seed 5051 · one intervention chunk, then native continuation · illustrative case",
        "recovery",
        note="This is a positive illustrative case, selected to explain the mechanism, not a representative success rate. The four-case table on the preceding slide is the quantitative result. The five-column video shows native, hold-gripper, deeper+hold, self-future, and future-placement. In this case direct holds and the future edit succeed; the future edit does not replicate in the later two-case follow-up. Terminal frames are held explicitly by the source video. PowerPoint embeds the video; PDF and speaker notes link the public copy.",
        foot="Embedded 9.5-second rollout · the previous slide contains all four tested cases",
    )
    video = base / "media/seed5051_placement_recovery.mp4"
    media = output / "media"
    media.mkdir(exist_ok=True)
    shutil.copy2(video, media / video.name)
    import imageio_ffmpeg

    poster = media / "seed5051_poster.png"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-ss",
            "3.5",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-update",
            "1",
            str(poster),
        ],
        check=True,
        capture_output=True,
    )
    # Movie data is embedded, so presentation playback does not depend on Lambda.
    s.shapes.add_movie(
        str(video),
        Inches(0.45),
        Inches(2.0),
        Inches(9.1),
        Inches(2.39),
        mime_type="video/mp4",
        poster_frame_image=str(poster),
    )
    url = f"{HF}/resolve/c08a9f313699c20202563769842ee85a58365cb9/contact_pilot_20261221/media/{video.name}"
    d.text(s, "play the rollout ↗", 0.5, 4.63, 3.0, 0.38, 17, BLUE, link=url)
    d.text(
        s,
        "A positive example; future edit recovered only 1/4 cases overall.",
        3.15,
        4.63,
        6.35,
        0.5,
        15,
    )

    s = d.slide(
        "what the new experiments establish",
        source=["mechanism", "selection", "recovery"],
        note="This slide maps the evidence back to the mentor's suggestions. The mechanistic requests are substantially addressed within the selected Cosmos3 state population: single-call insertion, layer-group and layer16 tests, multiple and reciprocal donors, third-run K/V controls, and temporal-order controls. Route tests match a binary native-success label, not final object configurations. Closed-loop success transfer is retrospective and does not demonstrate improvement from a pre-outcome ranker. The recovery pilot gives a useful failure diagnosis and direct action rescue; a better-future capability result is still open.",
    )
    d.table(
        s,
        ["question", "new evidence"],
        [
            [
                "Does steering need continuous enforcement?",
                "One late native-state insertion: 0.981.",
            ],
            [
                "Can we localize beyond all 36 layers?",
                "Middle layers + values; third-run K/V redirects.",
            ],
            [
                "Does it follow the specific donor?",
                "Correct action donor in 440/440 swaps.",
            ],
            [
                "Does the effect reach task behavior?",
                "Retrospective closed-loop outcome transfer.",
            ],
            [
                "Can diagnosis help capabilities?",
                "Grasp hold rescues 2/4 selected failures.",
            ],
        ],
        y=1.4,
        row_h=0.54,
        widths=[0.47, 0.53],
        size=15,
    )
    d.text(
        s,
        "Still open: a reliable success gain from choosing and inserting a better future.",
        0.45,
        4.85,
        9.05,
        0.36,
        16,
        INK,
    )

    s = d.slide(
        "next: verify control at the release event",
        source=["recovery", "paused"],
        note="This is a proposed continuation of the paused experiment, not new results. Trigger at the observed release event instead of a fixed query. Before spending full rollouts, verify future-proprio grip edits delay release relative to both self-future and opposite-direction edits. The paused design had a four-case calibration gate and would launch16full continuations on four fresh seeds only if that gate passed. Only one one-chunk probe completed before the user stopped GPU work; the gate was not evaluated and no full continuation completed. The future intervention must be compared against a direct hold with the same trigger and action budget. No experiments were restarted for this presentation.",
    )
    for y, title, body in [
        (
            1.35,
            "1. verify that the future edit controls release",
            "Event-triggered hold-future vs self-future and open-future controls.",
        ),
        (
            2.55,
            "2. test whether that control improves completion",
            "Fresh paired seeds; compare directly holding the gripper with future insertion.",
        ),
        (
            3.75,
            "3. expand only after the pilot passes",
            "Use difficult states and frozen stopping rules before broader evaluation.",
        ),
    ]:
        d.text(s, title, 0.45, y, 9, 0.43, 20, INK)
        d.text(s, body, 0.45, y + 0.47, 9, 0.55, 17)
    d.text(
        s,
        "Status: paused. One probe completed; no gate result or full-continuation result.",
        0.45,
        4.85,
        9,
        0.32,
        14,
    )

    # Backup slides preserve the scope and non-positive comparisons needed for review.
    a = read("views")["aggregate"]
    keys = ["action_exterior_only", "action_wrist_only", "action_full_video"]
    f = d.bars(
        "camera_views",
        ["exterior only", "wrist only", "full video"],
        [a[k]["mean"] for k in keys],
        [(a[k]["lower"], a[k]["upper"]) for k in keys],
        ylim=(0, 1.15),
        ylabel="action donor projection",
    )
    s = d.slide(
        "backup: both camera views contribute",
        "Cosmos 3 executed-video view factorization",
        "views",
        note22
        + "\nWhole-camera hybrids yield action projections0.387 exterior-only,0.483 wrist-only,0.871 fullvideo. The action interaction estimate is0.0016 [−0.029,0.031]. This supports influence from both views in this intervention, not independent semantic robot/object factors. Hybrid validity and semantic interpretation remain unresolved.",
        backup=True,
        foot="22 states · camera-view factorization does not isolate robot vs object semantics",
    )
    d.picture(s, f, 0.65, 1.55, 8.7, 3.5)

    c = cap["policy_validation"]["complete_state_metrics"]
    labels = [
        ("native", "native"),
        ("random4", "random action (4)"),
        ("value4", "selected action (4)"),
        ("value5", "selected action (5)"),
        ("value4_wrist", "selected wrist future"),
        ("self_clamp", "self clamp"),
    ]
    rows = [
        [
            label,
            f"{round(c[k]['success'] * 20)}/20",
            f"{c[k]['restricted_completion_steps']:.1f}",
            f"{c[k]['inference_calls']:.1f}",
        ]
        for k, label in labels
    ]
    s = d.slide(
        "backup: broad capability comparison",
        "Cosmos Policy · 10 tasks × 1 state × 2 seeds per arm",
        "capability",
        note="200/200 planned validation episodes completed across10arms. This table shows key controls, with full metrics in the linked source. For wrist-future vs native, success difference +.05 [−.15,.30]; vs selected4action,0 [−.15,.15]; vs self-clamp,−.05 [−.15,0]. Physical completion charges failures the full520action budget; inference calls are separate. Fresh-task pathway replication (sixstates/twoseeds) did not reproduce the discovery claim that future blocking helps efficiency: the blocked arm was13.4steps worse than unblocked [0.6,34.8]. Do not cherry-pick the initial discovery gain.",
        backup=True,
        foot="Descriptive small-state comparisons · inference cost is additional to physical execution",
    )
    d.table(
        s,
        ["method", "success", "physical steps", "model calls"],
        rows,
        y=1.53,
        row_h=0.43,
        widths=[0.40, 0.17, 0.22, 0.21],
        size=14,
    )
    d.text(
        s,
        "No established insertion advantage over direct selection or self-clamp controls.",
        0.5,
        4.82,
        9,
        0.35,
        15,
    )

    rows = []
    for k, label in [
        ("native", "native"),
        ("random5", "random action (5)"),
        ("value4", "selected action (4)"),
        ("value5", "selected action (5)"),
        ("self_clamp", "self clamp"),
        ("value4_wrist", "selected wrist future"),
        ("random4_wrist", "random wrist future"),
    ]:
        rows.append([label, *[f"{c['arms'][k]['successes']}/12" for c in difficulty]])
    s = d.slide(
        "backup: fresh-seed difficult-state comparison",
        "168 complete rollouts · 12 paired seeds × 7 methods × 2 selected conditions",
        "difficulty",
        note="State selection used native success only. Task3/init43 is the drawer task; task8/init42 is the other frozen difficult condition. All prespecified Holm-adjusted primary comparisons are non-significant. Best-looking methods differ between the two conditions. They are one physical state per task, so these are conditional seed-level comparisons. The follow-up with8newdrawer seeds found native2/8,random2 4/8,value2 4/8,self_refine2 3/8; refinement did not beat equal-compute controls.",
        backup=True,
        foot="Fresh evaluation seeds · conditional on two selected physical states · no significant primary gain",
    )
    d.table(
        s,
        ["method", "drawer: task 3 / state 43", "task 8 / state 42"],
        rows,
        y=1.48,
        row_h=0.39,
        widths=[0.4, 0.3, 0.3],
        size=14,
    )

    drawer = read("drawer")["matched_complete_cohort"]["arms"]
    rows = [
        [label, f"{drawer[k]['successes']}/13"]
        for k, label in [
            ("native", "native"),
            ("random4", "random action (4)"),
            ("drawer4", "goal-ranked action (4)"),
            ("drawer5", "goal-ranked action (5)"),
            ("drawer4_all", "goal-ranked full future"),
            ("drawer4_wrist", "goal-ranked wrist future"),
            ("random4_all", "random full future"),
        ]
    ]
    s = d.slide(
        "backup: explicit bowl-in + drawer-close ranking",
        "Common 13-seed cohort from the stopped drawer-goal campaign",
        "drawer",
        note="The goal ranker scores predicted bowl placement and drawer closure before execution. These methods were stopped after accumulating negative evidence:95completed episodes,2interrupted outcomes unknown,7smoke episodesexcluded. The displayed commoncohort has13matched seeds perarm. Stopping was informed by outcomes, so fixed-sample significance claims and confirmatory intervals are inappropriate. The selected fullfuture and selected5action arms both had5/13success; randomfullfuture7/13 andnative6/13. This does not support an explicitgoal-ranking benefit.",
        backup=True,
        foot="Outcome-informed stopping · descriptive counts only · interrupted runs are not counted as failures",
    )
    d.table(
        s,
        ["method", "full-task success"],
        rows,
        y=1.48,
        row_h=0.39,
        widths=[0.73, 0.27],
        size=14,
    )

    s = d.slide(
        "backup: interpretation boundaries",
        source=["mechanism", "selection", "recovery"],
        note="Limitations are attached to claims rather than reserved only for this slide. The principal positive findings concern causal steering and localization within selected states. Stronger conclusions about prospective consequence reasoning and general task success still require tests that separate robot/action information from object outcomes, representative states, and successful pre-outcome selection under direct-action/random/self controls.",
        backup=True,
    )
    d.table(
        s,
        ["evidence", "what remains unresolved"],
        [
            [
                "Single-call and multi-donor steering",
                "Natural inference strength; arbitrary-state generalization.",
            ],
            [
                "Layer/value/third-run K/V interventions",
                "Interpretable features; inverse dynamics vs consequence use.",
            ],
            [
                "Temporal and camera-view controls",
                "On-distribution validity; isolated semantic content.",
            ],
            [
                "Same-success route transfer",
                "Matched final object configurations, not just binary outcomes.",
            ],
            [
                "Closed-loop transfer / recovery pilot",
                "A reliable prospective gain beyond direct-action controls.",
            ],
        ],
        y=1.42,
        row_h=0.62,
        widths=[0.42, 0.58],
        size=14,
    )

    s = d.slide(
        "backup: evidence and reproducibility",
        source=["mechanism", "selection", "capability", "recovery"],
        note="The source bundle includes hashes for every local aggregate used. November mechanismresults are inresults/cosmos3_mechanism_v1; selection combinesv1 andv1_block2 while averaging repeated blocks withinstate. Decembercampaignreports distinguish completed,incomplete,error,andexploratoryresults. Drawerphysics/recovery payloads were published publicly andverified. All four native recovery continuations replay exactly. The presentation was built from these archived results with CPU-only plotting and document rendering; no GPU job was started. Style reference: human1m-annotation-value-experiments meetingdecks from2026-11-13,2026-11-16,and2026-10-19.",
        backup=True,
    )
    for y, title, body, link in [
        (
            1.35,
            "mechanism and selection",
            "22 saved states; all-pair interventions, timing, K/V, and continuations.",
            source_url("mechanism"),
        ),
        (
            2.43,
            "capability campaigns",
            "Complete reports retain direct-action controls and independent follow-ups.",
            HF,
        ),
        (
            3.51,
            "drawer diagnosis and recovery",
            "Exact native replay; 20/20 continuations; public videos and contact logs.",
            source_url("recovery"),
        ),
    ]:
        d.text(s, title + " ↗", 0.45, y, 9, 0.42, 20, BLUE, link=link)
        d.text(s, body, 0.45, y + 0.48, 9, 0.52, 16)
    d.text(
        s,
        "All experiment jobs remain paused. This update uses archived results only.",
        0.45,
        4.82,
        9,
        0.35,
        15,
    )

    evidence_dir = output / "evidence"
    evidence_dir.mkdir(exist_ok=True)
    for key in ["mechanism", "views", "selection", "recovery", "physics"]:
        shutil.copy2(ROOT / SOURCES[key], evidence_dir / (key + ".json"))
    # Keep compact aggregate evidence; do not publish unrelated machine metadata.
    compact = {
        name: {
            "completed": v.get("completed"),
            "metrics": v.get("complete_state_metrics"),
            "comparisons": v.get("complete_state_comparisons"),
        }
        for name, v in cap.items()
        if name
        in [
            "policy_validation",
            "pathway_discovery",
            "pathway_replication",
            "self_refinement",
        ]
    }
    (evidence_dir / "capability-summary.json").write_text(
        json.dumps(compact, indent=2) + "\n"
    )
    d.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.output_dir.resolve())
