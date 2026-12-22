#!/usr/bin/env python3
"""Restyle the archived mentor update with the reference deck's native layouts.

Requires python-pptx and Pillow. Run after build_mentor_update.py. Uses existing
figures, notes, and video; it does not run experiments or change result values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# Same scientific sequence and evidence as the original 23-slide update.
SLIDES = [
    ("updates 12/22", ["nicole + harsh"], None),
    (
        "from last time",
        [
            "the paper showed that changing imagined futures changes actions",
            "we wanted to understand when and where the future affects the action",
            "we also wanted to test whether this can improve task success",
        ],
        None,
    ),
    (
        "new experiments",
        [
            "one-time insertion and multiple donor futures",
            "layer groups, keys vs. values, and third-run K/V controls",
            "closed-loop task completion and a targeted drawer recovery pilot",
        ],
        None,
    ),
    (
        "one-time insertion",
        [
            "one late insertion gives 0.981 donor projection across 22 selected states; 0 = recipient, 1 = donor",
        ],
        "one_time_insertion.png",
    ),
    (
        "multiple donors",
        [
            "five native branches per state; swap each future into every other branch",
            "the action identifies the correct donor in 440/440 swaps",
            "mean projection toward the inserted donor: 0.981",
            "these are repeated swaps within 22 selected states, not 440 independent states",
        ],
        None,
    ),
    (
        "layer localization",
        [
            "middle layers have the largest group effect; layer 16 alone removes 0.360 projection units (22 states)",
        ],
        "layer_localization.png",
    ),
    (
        "keys and values",
        [
            "replacing values removes 0.711 projection units; replacing keys removes 0.132",
            "keep future B inserted, but replace future K/V with those from a third run C",
            "the action then identifies C in 22/22 states (projection onto C: 0.942)",
            "this supports content-specific redirection through the future interface",
        ],
        None,
    ),
    (
        "temporal order",
        [
            "scrambling or reversing future frames weakens donor identification; these altered futures may be off distribution",
        ],
        "temporal_order.png",
    ),
    (
        "closed-loop continuation",
        [
            "when both native branches succeed, the inserted action still follows the donor route (projection: 0.985)",
            "inserted continuations succeed 92.5% of the time in this 14-state subgroup",
            "when native outcomes differ, success rates move toward the donor's rate (14 states; retrospective analysis)",
            "matching success labels does not mean matching final object states",
        ],
        None,
    ),
    (
        "testing for better task success",
        [
            "generate future/action pairs from the same state and rank the futures before execution",
            "compare executing the selected action with inserting its future into another run",
            "include random selection, self-future, and matched-compute controls",
            "we have not yet found a reliable overall success gain from future ranking",
        ],
        None,
    ),
    (
        "a harder drawer task",
        [
            'task: "put the black bowl in the bottom drawer of the cabinet and close it"',
            "select difficult states using native-policy rollouts only",
            "native policy succeeds on 4/12 fresh seeds at the selected drawer state",
            "task success requires both the bowl inside and the drawer closed",
        ],
        None,
    ),
    (
        "why the drawer stays open",
        [
            "all 60 failures have the bowl inside; tilted placement is associated with a remaining drawer gap (one task/state)",
        ],
        "drawer_obstruction_association.png",
    ),
    (
        "physics check",
        [
            "seating the bowl makes the same push complete the task in 2/2 cases; simulator edits are diagnostic only",
        ],
        "same_push_physics_control.png",
    ),
    (
        "recovery pilot",
        [
            "four previously failed trajectories; change one action chunk, then return to the native policy",
            "native: 0/4; hold gripper: 2/4; deeper + hold: 2/4",
            "self-future: 0/4; edited future: 1/4 (0/2 in the follow-up)",
            "direct grasp-hold recovery is promising; the future-edit result has not replicated",
        ],
        None,
    ),
    (
        "example rollout",
        [
            "seed 5051 is a positive example; the previous slide shows all four tested cases",
            "play the rollout",
        ],
        "video",
    ),
    (
        "what we learned",
        [
            "one insertion can strongly steer the action toward a specific donor",
            "the layer and K/V tests give more precise mechanistic localization",
            "diagnosing the drawer failure led to recovery in 2/4 selected failures",
            "a reliable success gain from choosing better futures remains open",
        ],
        None,
    ),
    (
        "next steps",
        [
            "trigger the intervention at release rather than at a fixed action step",
            "first verify that editing the future actually delays release",
            "then compare future insertion with directly holding the gripper on fresh seeds",
            "experiments are paused; the release-triggered pilot is not yet evaluated",
        ],
        None,
    ),
    (
        "backup: camera views",
        [
            "both views contribute across 22 selected states; this does not isolate robot vs. object information",
        ],
        "camera_views.png",
    ),
    (
        "backup: capability comparison",
        [
            "10 tasks × 2 seeds per arm; no established insertion advantage over direct selection or self-clamp",
        ],
        "table",
    ),
    (
        "backup: difficult states",
        [
            "12 fresh seeds per method at each selected state; no significant primary gain",
        ],
        "table",
    ),
    (
        "backup: drawer-goal ranking",
        [
            "13 matched seeds; stopped after negative evidence, so these counts are descriptive",
        ],
        "table",
    ),
    (
        "backup: remaining questions",
        [
            "how well do the mechanistic findings generalize beyond selected states?",
            "is the future used for object consequences, or mainly robot/action information?",
            "can we match final object states while changing the depicted route?",
            "can future selection improve success beyond direct-action and random controls?",
        ],
        None,
    ),
    (
        "backup: evidence",
        [
            "mechanism and selection: 22 saved states across six RoboLab tasks",
            "drawer pilot: 20 complete continuations; all four native branches replay exactly",
            "speaker notes retain the full sources, uncertainty, and interpretation limits",
            "artifacts are public on Hugging Face; no experiments were restarted for this update",
        ],
        None,
    ),
]


def bullet_text(shape, texts, paragraph_style):
    """Use the reference slide's ordinary body paragraph formatting."""
    frame = shape.text_frame
    frame.clear()
    for i, value in enumerate(texts):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p._p.insert(0, deepcopy(paragraph_style))
        p.text = value


def picture(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    slide.shapes.add_picture(
        str(path),
        Inches(x + (w - pw) / 2),
        Inches(y + (h - ph) / 2),
        width=Inches(pw),
        height=Inches(ph),
    )


def table(slide, original):
    source = next(sh.table for sh in original.shapes if sh.has_table)
    rows = [[c.text for c in row.cells] for row in source.rows]
    result = slide.shapes.add_table(
        len(rows), len(rows[0]), Inches(0.44), Inches(1.38), Inches(9.12), Inches(3.18)
    ).table
    total = sum(c.width for c in source.columns)
    for new, old in zip(result.columns, source.columns):
        new.width = int(Inches(9.12) * old.width / total)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = result.cell(i, j)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(14)
                    run.font.bold = i == 0
                    run.font.color.rgb = RGBColor(0, 0, 0)
            # Simple black grid, like the tables in the reference decks.
            for edge in ("lnL", "lnR", "lnT", "lnB"):
                line = OxmlElement(f"a:{edge}")
                line.set("w", "6350")
                fill = OxmlElement("a:solidFill")
                color = OxmlElement("a:srgbClr")
                color.set("val", "808080")
                fill.append(color)
                line.append(fill)
                cell._tc.get_or_add_tcPr().append(line)


def simplify(input_dir: Path, template: Path, output_dir: Path):
    name = "imagined-futures-mentor-update-2026-12-22"
    original = Presentation(input_dir / f"{name}.pptx")
    assert len(original.slides) == len(SLIDES)
    deck = Presentation(template)
    # The reference's native title/body layouts and theme are retained exactly.
    paragraph_style = deepcopy(
        deck.slides[1].placeholders[1].text_frame.paragraphs[0]._p.pPr
    )
    for slide_id in list(deck.slides._sldIdLst):
        deck.part.drop_rel(slide_id.rId)
        deck.slides._sldIdLst.remove(slide_id)
    # Remove section metadata tied to the deleted reference slides.
    for extension in list(
        deck._element.findall(
            "{http://schemas.openxmlformats.org/presentationml/2006/main}extLst"
        )
    ):
        deck._element.remove(extension)
    deck.core_properties.title = "Imagined futures — mentor update"
    deck.core_properties.author = "Nicole Ma and Harsh Singh"
    deck.core_properties.subject = "Default slide layout revision"
    deck.core_properties.comments = ""
    output_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("figures", "media", "evidence"):
        shutil.copytree(input_dir / folder, output_dir / folder, dirs_exist_ok=True)
    shutil.copy2(
        input_dir / "source-provenance.json", output_dir / "source-provenance.json"
    )
    manifest, notes = [], []
    for i, (title, bullets, visual) in enumerate(SLIDES):
        slide = deck.slides.add_slide(deck.slide_layouts[0 if i == 0 else 2])
        slide.shapes.title.text = title
        body = slide.placeholders[1]
        if i == 0:
            body.text = bullets[0]
        else:
            bullet_text(body, bullets, paragraph_style)
        if visual:
            # Set the full rectangle: partial placeholder transforms can make
            # inherited widths become zero when imported by LibreOffice.
            body.left, body.width = Inches(0.34), Inches(9.32)
            body.top, body.height = Inches(4.53), Inches(1.0)
            if visual == "table":
                table(slide, original.slides[i])
            elif visual == "video":
                video = output_dir / "media/seed5051_placement_recovery.mp4"
                poster = output_dir / "media/seed5051_poster.png"
                slide.shapes.add_movie(
                    str(video),
                    Inches(0.44),
                    Inches(1.6),
                    Inches(9.12),
                    Inches(2.394),
                    mime_type="video/mp4",
                    poster_frame_image=str(poster),
                )
                body.top, body.height = Inches(4.22), Inches(1.05)
                body.text_frame.paragraphs[1].runs[0].hyperlink.address = (
                    "https://huggingface.co/datasets/nicolesplaining/imagined-future-capability-20261219/resolve/"
                    "c08a9f313699c20202563769842ee85a58365cb9/contact_pilot_20261221/media/"
                    "seed5051_placement_recovery.mp4"
                )
            else:
                picture(slide, output_dir / "figures" / visual, 0.45, 1.28, 9.10, 3.20)
        note = original.slides[i].notes_slide.notes_text_frame.text
        note = note.replace(
            "Left chart is representative seed5003; right table reports both cases.",
            "The chart shows seed5003; both tested cases support the caption.",
        ).replace(
            "four-case table on the preceding slide",
            "four-case results on the preceding slide",
        )
        slide.notes_slide.notes_text_frame.text = note
        notes.append(f"SLIDE {i + 1}: {title}\n{note}")
        manifest.append(
            {
                "slide": i + 1,
                "title": title,
                "backup": i >= 17,
                "layout": slide.slide_layout.name,
            }
        )
    deck.save(output_dir / f"{name}-simple.pptx")
    (output_dir / "speaker-notes.txt").write_text("\n\n".join(notes) + "\n")
    (output_dir / "slide-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    provenance = {
        "reference": "singhh5050/human1m-annotation-value-experiments/documents/meetings/2026-11-16/presentation.source.pptx",
        "reference_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        "original_presentation_sha256": hashlib.sha256(
            (input_dir / f"{name}.pptx").read_bytes()
        ).hexdigest(),
        "changes": "Native reference title/body layouts; ordinary bullets; short titles; no custom callouts, sidebars, source footers, or slide numbers. Sources retained in notes.",
    }
    (output_dir / "style-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(output_dir / f"{name}-simple.pptx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    simplify(
        args.input_dir.resolve(), args.template.resolve(), args.output_dir.resolve()
    )
