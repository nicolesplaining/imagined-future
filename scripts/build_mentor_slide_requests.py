#!/usr/bin/env python3
"""Prepare native Google Slides requests for the inspected blank mentor deck.

Reads the archived slide manifest and quantitative evidence. Makes no API calls.
Refuses a nonempty destination. Scientific plots remain images; narrative text,
tables, and speaker notes are native editable Slides objects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def geometry(page, x, y, width, height):
    return {
        "pageObjectId": page,
        "size": {
            "width": {"magnitude": width * 72, "unit": "PT"},
            "height": {"magnitude": height * 72, "unit": "PT"},
        },
        "transform": {
            "scaleX": 1,
            "scaleY": 1,
            "translateX": x * 72,
            "translateY": y * 72,
            "unit": "PT",
        },
    }


def build(template, artifacts, publication, output):
    raw = json.loads(template.read_text())
    deck = raw.get("structuredContent", raw)
    assert len(deck["slides"]) == 1, "Expected the inspected one-slide blank deck"
    slide = deck["slides"][0]
    assert not any(
        t.get("textRun", {}).get("content", "").strip()
        for e in slide.get("pageElements", [])
        for t in e.get("shape", {}).get("text", {}).get("textElements", [])
    ), "Refusing to overwrite existing presentation content"
    layouts = {p["layoutProperties"]["name"]: p for p in deck["layouts"]}
    layout = layouts["TITLE_AND_BODY"]
    manifest = json.loads((artifacts / "slide-manifest.json").read_text())
    evidence = json.loads((artifacts / "quantitative-evidence.json").read_text())
    base_url = json.loads(publication.read_text())["image_base_url"]
    requests, plan, notes = [], [], []
    for i, spec in enumerate(manifest):
        if i == 0:
            page = slide["objectId"]
            placeholders = {
                e["shape"]["placeholder"]["type"]: e["objectId"]
                for e in slide["pageElements"]
                if "placeholder" in e.get("shape", {})
            }
            title, body = placeholders["CENTERED_TITLE"], placeholders["SUBTITLE"]
        else:
            page = f"mentor_20261222_{i + 1:02d}"
            title, body = f"{page}_title", f"{page}_body"
            requests.append(
                {
                    "createSlide": {
                        "objectId": page,
                        "slideLayoutReference": {"layoutId": layout["objectId"]},
                        "placeholderIdMappings": [
                            {
                                "layoutPlaceholder": {"type": "TITLE", "index": 0},
                                "objectId": title,
                            },
                            {
                                "layoutPlaceholder": {"type": "BODY", "index": 0},
                                "objectId": body,
                            },
                        ],
                    }
                }
            )
        plan.append(
            {
                "page": page,
                "role": spec["title"],
                "exemplar_or_layout": slide["objectId"]
                if i == 0
                else layout["objectId"],
                "method": "populate existing empty title placeholders"
                if i == 0
                else "create from inspected title-and-body layout",
                "evidence": spec.get("evidence"),
            }
        )
        requests.extend(
            [
                {"insertText": {"objectId": title, "text": spec["title"]}},
                {"insertText": {"objectId": body, "text": "\n".join(spec["bullets"])}},
            ]
        )
        if i:
            requests.append(
                {
                    "createParagraphBullets": {
                        "objectId": body,
                        "textRange": {"type": "ALL"},
                        "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE",
                    }
                }
            )
        notes.append(
            {
                "page": page,
                "text": spec["notes"]
                + (
                    "\n\nSources:\n" + "\n".join(spec["sources"])
                    if spec["sources"]
                    else ""
                ),
            }
        )
        if not spec.get("evidence"):
            continue
        item = evidence[spec["evidence"]]
        # Match the inspected body placeholder's 3,000,000 EMU base size.
        body_shape = next(
            e
            for e in layout["pageElements"]
            if e.get("shape", {}).get("placeholder", {}).get("type") == "BODY"
        )
        size = body_shape["size"]
        assert size["width"]["unit"] == size["height"]["unit"] == "EMU"
        requests.append(
            {
                "updatePageElementTransform": {
                    "objectId": body,
                    "applyMode": "ABSOLUTE",
                    "transform": {
                        "scaleX": 9.32 * 914400 / size["width"]["magnitude"],
                        "scaleY": 0.55 * 914400 / size["height"]["magnitude"],
                        "translateX": 0.34 * 72,
                        "translateY": 1.26 * 72,
                        "unit": "PT",
                    },
                }
            }
        )
        if "image" in item:
            with Image.open(artifacts / item["image"]) as im:
                iw, ih = im.size
            ratio = min(9.12 / iw, 2.95 / ih)
            w, h = iw * ratio, ih * ratio
            requests.append(
                {
                    "createImage": {
                        "objectId": f"{page}_figure",
                        "url": f"{base_url}/{item['image']}",
                        "elementProperties": geometry(
                            page, 0.44 + (9.12 - w) / 2, 1.82 + (2.95 - h) / 2, w, h
                        ),
                    }
                }
            )
        else:
            table = f"{page}_table"
            rows = [item["headers"], *item["rows"]]
            requests.append(
                {
                    "createTable": {
                        "objectId": table,
                        "rows": len(rows),
                        "columns": len(rows[0]),
                        "elementProperties": geometry(page, 0.44, 1.88, 9.12, 2.83),
                    }
                }
            )
            for c, width in enumerate(item["widths"]):
                requests.append(
                    {
                        "updateTableColumnProperties": {
                            "objectId": table,
                            "columnIndices": [c],
                            "tableColumnProperties": {
                                "columnWidth": {
                                    "magnitude": 9.12 * 72 * width,
                                    "unit": "PT",
                                }
                            },
                            "fields": "columnWidth",
                        }
                    }
                )
            for r, values in enumerate(rows):
                for c, value in enumerate(values):
                    location = {"rowIndex": r, "columnIndex": c}
                    requests.extend(
                        [
                            {
                                "insertText": {
                                    "objectId": table,
                                    "cellLocation": location,
                                    "text": value,
                                }
                            },
                            {
                                "updateTextStyle": {
                                    "objectId": table,
                                    "cellLocation": location,
                                    "textRange": {"type": "ALL"},
                                    "style": {
                                        "fontFamily": "Arial",
                                        "fontSize": {"magnitude": 16, "unit": "PT"},
                                        "bold": r == 0,
                                        "foregroundColor": {
                                            "opaqueColor": {
                                                "rgbColor": {
                                                    "red": 0,
                                                    "green": 0,
                                                    "blue": 0,
                                                }
                                            }
                                        },
                                    },
                                    "fields": "fontFamily,fontSize,bold,foregroundColor",
                                }
                            },
                            {
                                "updateParagraphStyle": {
                                    "objectId": table,
                                    "cellLocation": location,
                                    "textRange": {"type": "ALL"},
                                    "style": {
                                        "spaceAbove": {"magnitude": 0, "unit": "PT"},
                                        "spaceBelow": {"magnitude": 0, "unit": "PT"},
                                    },
                                    "fields": "spaceAbove,spaceBelow",
                                }
                            },
                        ]
                    )
            requests.append(
                {
                    "updateTableCellProperties": {
                        "objectId": table,
                        "tableCellProperties": {
                            "contentAlignment": "MIDDLE",
                            "tableCellBackgroundFill": {
                                "solidFill": {
                                    "color": {
                                        "rgbColor": {"red": 1, "green": 1, "blue": 1}
                                    },
                                    "alpha": 1,
                                }
                            },
                        },
                        "fields": "contentAlignment,tableCellBackgroundFill",
                    }
                }
            )
        caption = f"{page}_caption"
        requests.extend(
            [
                {
                    "createShape": {
                        "objectId": caption,
                        "shapeType": "TEXT_BOX",
                        "elementProperties": geometry(page, 0.44, 4.85, 9.12, 0.62),
                    }
                },
                {"insertText": {"objectId": caption, "text": item["caption"]}},
                {
                    "updateTextStyle": {
                        "objectId": caption,
                        "textRange": {"type": "ALL"},
                        "style": {
                            "fontFamily": "Arial",
                            "fontSize": {"magnitude": 12, "unit": "PT"},
                            "foregroundColor": {
                                "opaqueColor": {
                                    "rgbColor": {
                                        "red": 0.31,
                                        "green": 0.31,
                                        "blue": 0.31,
                                    }
                                }
                            },
                        },
                        "fields": "fontFamily,fontSize,foregroundColor",
                    }
                },
                {
                    "updateParagraphStyle": {
                        "objectId": caption,
                        "textRange": {"type": "ALL"},
                        "style": {
                            "lineSpacing": 100,
                            "spaceAbove": {"magnitude": 0, "unit": "PT"},
                            "spaceBelow": {"magnitude": 0, "unit": "PT"},
                        },
                        "fields": "lineSpacing,spaceAbove,spaceBelow",
                    }
                },
            ]
        )
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [
        (
            "native-requests.json",
            {
                "presentation_id": deck["presentationId"],
                "requests": requests,
                "write_control": {"requiredRevisionId": deck["revisionId"]},
            },
        ),
        ("native-plan.json", plan),
        ("native-notes.json", notes),
    ]:
        (output / name).write_text(json.dumps(value, indent=2) + "\n")
    print(
        json.dumps(
            {"slides": len(plan), "requests": len(requests), "output": str(output)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--publication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.template, args.artifacts, args.publication, args.output)
