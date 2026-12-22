#!/usr/bin/env python3
"""Build a short mentor update using the reference deck's default layouts.

Requires python-pptx. Uses archived findings only; does not run experiments.
The visible slides keep the main conclusions; notes retain measurements,
source links, and the limits of each result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from pptx import Presentation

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
            "in Cosmos 3, we restored the original future information in different layers and measured how much steering disappeared",
            "the strongest group effect was in layers 12–23; patching layer 16 alone also had a large effect",
            "we can now target a smaller part of the model than the paper's all-layer intervention",
        ],
        "notes": "Across the same 22 selected states and six RoboLab tasks, donor action projection averaged 0.987. Restoring recipient future K/V in layers 12–23 removed 0.658 projection units [0.601, 0.712]. Layer 16 alone removed 0.360 [0.272, 0.453]; layer 16 was selected on excluded calibration tasks. Early layers 0–11 removed 0.007, late layers 24–35 removed 0.179, and all 36 removed 0.866. Intervals are descriptive state-bootstrap intervals. Overlapping layer interventions are not additive causal shares. This is layer/interface localization, not a fully understood circuit or evidence that all relevant computation lies in one layer.",
        "sources": [MECHANISM],
    },
    {
        "title": "one late insertion is enough for strong steering",
        "bullets": [
            "the paper repeatedly enforced the inserted future while the action was generated",
            "we now inserted it just once, late in generation",
            "this changed actions almost as strongly as repeated insertion (22 tested states)",
        ],
        "notes": "This is the native-state insertion experiment, not a single-call clean-target clamp. Insert the donor's recorded noisy future state at the matching sampler call and preserve that call's model clean estimate at the sampler boundary; other calls remain native. Late-call action projection was 0.981 [0.969, 0.991], compared with 0.987 [0.968, 1.005] for all-call enforcement in this suite. The result concerns directional action steering, not identical full actions or task-success equivalence. Only the early call-0 condition was physically executed in this timing suite. These are selected saved states, not a random-state population.",
        "sources": [MECHANISM],
    },
    {
        "title": "the action follows the future we choose",
        "bullets": [
            "we tested five different futures from each starting state",
            "in all 440 swaps, the resulting action was closest to the action associated with the inserted future",
            "we tested these swaps across 22 saved states",
        ],
        "notes": "Five native branches give 20 ordered swaps per state. All 440 swaps across 22 selected saved states identified the correct nearest native action. Mean projection toward the selected donor was 0.981 [0.970, 0.990]; reciprocal-direction projection was 0.993 [0.976, 1.009]. Donor action coordinates were never inserted. Swaps within a state are repeated measures, not independent population samples. This demonstrates donor-specific action control within the selected states, not guaranteed success or consequence reasoning.",
        "sources": [MECHANISM],
    },
    {
        "title": "can this control improve task success?",
        "bullets": [
            "selecting and inserting futures has not yet reliably improved task success",
            "we then focused on a specific Cosmos Policy failure: the bowl goes inside, but the drawer will not close",
            "we found that a tilted bowl physically blocks the drawer; seating it flat lets the same push close it",
        ],
        "notes": "This is a transition from the Cosmos 3 mechanistic experiments to a separate Cosmos Policy capability study, not a claim that the middle-layer result itself produced the recovery. Broad rankings and explicit drawer-goal rankings did not establish a reliable benefit over direct-action, random, and self-future controls. In the drawer campaign, all 60 failures among 95 completed episodes had bowl-inside true but drawer-closed false. Two exact-replay diagnostic cases showed that seating the bowl flat/deeper allowed the same recorded push to finish the task; unchanged replay stayed open. These simulator state edits establish obstruction in those cases, not deployable policy gains. The task/state is one selected LIBERO drawer condition.",
        "sources": [
            f"{HF}/tree/main/campaign_v1",
            f"{HF}/tree/main/drawer_goal_20261220",
            RECOVERY,
        ],
    },
    {
        "title": "targeting the failure recovered two runs",
        "bullets": [
            "we kept the gripper closed a little longer during placement, then returned to the normal policy",
            "this completed the task in 2 of 4 previously failed runs",
            "this used direct action control; editing the future has not reliably reproduced the improvement",
        ],
        "notes": "Small conditional pilot: four previously failed native trajectories from one LIBERO task/initial state, five arms, 20 complete continuations. After a shared prefix, change one 16-action chunk at step 144, then continue natively under the original total 520-action budget. Native 0/4; direct hold-gripper 2/4; deeper plus hold 2/4; self-future control 0/4; future-proprio edit 1/4. Direct hold recovered one of the first two cases and one of the two follow-up cases. The future edit recovered one screening case but 0/2 follow-up cases; its intended inward placement change was not achieved. These are selected-failure recovery counts, not a population success-rate gain. The evidence supports a useful physical diagnosis and a direct-action pilot, not reliable future-based capability improvement. Exact native replay and intervention payload audits passed.",
        "sources": [RECOVERY],
    },
    {
        "title": "next: get the same recovery by changing the future",
        "bullets": [
            "first check whether changing the predicted future actually makes the gripper hold longer",
            "then compare it with direct gripper control on new runs",
            "the goal is to turn future steering into a repeatable improvement in task completion",
        ],
        "notes": "Proposed next experiment, not completed evidence. Use an observed-release trigger rather than a fixed query. First compare a hold-future edit against self-future and opposite-direction edits to verify actual release control. Only then compare full-task recovery against direct hold on fresh paired seeds. The release-triggered pilot remains paused: one one-chunk probe completed, the calibration gate was not evaluated, and no full continuations completed. No GPU jobs were restarted for this deck.",
        "sources": [
            RECOVERY,
            f"{HF}/tree/149507cb9aecdc78d378522b49e1dc12927b3cf6/release_pilot_20261221",
        ],
    },
]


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
    deck.core_properties.subject = "Eight-slide mentor update"
    deck.core_properties.comments = ""
    output_dir.mkdir(parents=True, exist_ok=True)
    notes, manifest = [], []
    for i, spec in enumerate(SLIDES):
        slide = deck.slides.add_slide(deck.slide_layouts[0 if i == 0 else 2])
        slide.shapes.title.text = spec["title"]
        if i == 0:
            slide.placeholders[1].text = spec["bullets"][0]
        else:
            bullet_text(slide.placeholders[1], spec["bullets"], paragraph_style)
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
        "changes": "Reduced to eight default title/body slides. One logical story: prior steering result, where and when the effect acts, donor specificity, capability goal, targeted recovery, next experiment. Technical details and sources remain in notes; no appendix.",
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
