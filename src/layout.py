"""Reconstruct simple reading order and text structure from OCR boxes."""

import json
import re
import statistics
import unicodedata
from collections.abc import Sequence


_ETHIOPIC_WORDSPACE = "\u1361"
_ATTACHING_PUNCTUATION = frozenset("።፣፤.,!?;:)]}")
_SENTENCE_ENDINGS = frozenset(".!?።")
_LIST_PREFIX = re.compile(r"^(?P<marker>[-*•]|\d+[.)])\s+(?P<body>.*)$")


def _normalize_token(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).replace(_ETHIOPIC_WORDSPACE, " ")
    return " ".join(normalized.split())


def _join_tokens(tokens: Sequence[str]) -> str:
    parts: list[str] = []
    for raw_token in tokens:
        token = _normalize_token(raw_token)
        if not token:
            continue
        if parts and token[0] in _ATTACHING_PUNCTUATION:
            parts[-1] += token
        else:
            parts.append(token)
    return " ".join(parts)


def _normalize_detection(item: Sequence[object]) -> dict:
    if len(item) != 3:
        raise ValueError("Each OCR item must contain [bbox, text, conf].")
    bbox, raw_text, raw_confidence = item
    text = _normalize_token(str(raw_text or ""))
    if not text:
        return {}
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("OCR bbox must be [x1, y1, x2, y2].")
    try:
        x1, y1, x2, y2 = (int(value) for value in bbox)
        confidence = float(raw_confidence)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("OCR bbox coordinates and confidence must be numeric.") from exc
    if x2 <= x1 or y2 <= y1:
        raise ValueError("OCR bbox must have positive width and height.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("OCR confidence must be between 0.0 and 1.0.")
    return {
        "bbox": [x1, y1, x2, y2],
        "text": text,
        "confidence": confidence,
    }


def _line_bbox(items: Sequence[dict]) -> list[int]:
    return [
        min(item["bbox"][0] for item in items),
        min(item["bbox"][1] for item in items),
        max(item["bbox"][2] for item in items),
        max(item["bbox"][3] for item in items),
    ]


def _line_vertical_match(line: dict, item: dict) -> bool:
    line_y1, line_y2 = line["bbox"][1], line["bbox"][3]
    item_y1, item_y2 = item["bbox"][1], item["bbox"][3]
    line_height = line_y2 - line_y1
    item_height = item_y2 - item_y1
    overlap = max(0, min(line_y2, item_y2) - max(line_y1, item_y1))
    smaller_height = min(line_height, item_height)
    center_delta = abs((line_y1 + line_y2) / 2 - (item_y1 + item_y2) / 2)
    return (
        overlap / smaller_height >= 0.5
        or center_delta <= 0.45 * max(line_height, item_height)
    )


def _build_lines(items: Sequence[dict]) -> list[dict]:
    lines: list[dict] = []
    ordered = sorted(
        items,
        key=lambda item: (
            (item["bbox"][1] + item["bbox"][3]) / 2,
            item["bbox"][0],
        ),
    )
    for item in ordered:
        matches = [line for line in lines if _line_vertical_match(line, item)]
        if matches:
            line = min(
                matches,
                key=lambda candidate: abs(
                    (candidate["bbox"][1] + candidate["bbox"][3]) / 2
                    - (item["bbox"][1] + item["bbox"][3]) / 2
                ),
            )
            line["items"].append(item)
            line["bbox"] = _line_bbox(line["items"])
        else:
            lines.append({"items": [item], "bbox": item["bbox"].copy()})

    built_lines = []
    for line in lines:
        line_items = sorted(line["items"], key=lambda item: item["bbox"][0])
        built_lines.append(
            {
                "text": _join_tokens([item["text"] for item in line_items]),
                "bbox": _line_bbox(line_items),
                "confidence": statistics.fmean(
                    item["confidence"] for item in line_items
                ),
            }
        )
    return sorted(built_lines, key=lambda line: (line["bbox"][1], line["bbox"][0]))


def _classify_line(line: dict, median_height: float) -> tuple[str, str | None, str]:
    text = line["text"]
    list_match = _LIST_PREFIX.match(text)
    if list_match:
        marker = list_match.group("marker")
        kind = "numbered_item" if marker[0].isdigit() else "bullet"
        return kind, marker, list_match.group("body")

    concise = len(text) <= 80 and len(text.split()) <= 8
    not_sentence = not text.endswith(tuple(_SENTENCE_ENDINGS))
    if line["bbox"][3] - line["bbox"][1] > median_height and concise and not_sentence:
        return "heading", None, text
    return "paragraph", None, text


def _make_block(
    block_type: str, lines: Sequence[dict], marker: str | None = None
) -> dict:
    text = " ".join(line["text"] for line in lines)
    block = {
        "type": block_type,
        "text": text,
        "bbox": [
            min(line["bbox"][0] for line in lines),
            min(line["bbox"][1] for line in lines),
            max(line["bbox"][2] for line in lines),
            max(line["bbox"][3] for line in lines),
        ],
        "confidence": statistics.fmean(line["confidence"] for line in lines),
        "lines": [
            {
                "text": line["text"],
                "bbox": line["bbox"],
                "confidence": line["confidence"],
            }
            for line in lines
        ],
    }
    if marker is not None:
        block["marker"] = marker
        match = _LIST_PREFIX.match(text)
        if match:
            block["text"] = match.group("body")
    return block


def build_layout(ocr_items: Sequence[Sequence[object]]) -> dict:
    """Build ordered heading, paragraph, and list blocks from OCR detections."""
    items = [_normalize_detection(item) for item in ocr_items]
    items = [item for item in items if item]
    if not items:
        return {"blocks": []}

    lines = _build_lines(items)
    median_height = statistics.median(
        line["bbox"][3] - line["bbox"][1] for line in lines
    )
    gap_limit = 1.5 * median_height
    classified = [
        (line, *_classify_line(line, median_height)) for line in lines
    ]

    blocks: list[dict] = []
    paragraph_lines: list[dict] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            blocks.append(_make_block("paragraph", paragraph_lines))
            paragraph_lines.clear()

    previous_line: dict | None = None
    for line, kind, marker, _ in classified:
        vertical_gap = (
            line["bbox"][1] - previous_line["bbox"][3]
            if previous_line is not None
            else 0
        )
        if kind != "paragraph" or (
            paragraph_lines and vertical_gap > gap_limit
        ):
            flush_paragraph()
        if kind == "paragraph":
            paragraph_lines.append(line)
        else:
            blocks.append(_make_block(kind, [line], marker))
        previous_line = line
    flush_paragraph()
    return {"blocks": blocks}


def layout_to_plain_text(layout: dict) -> str:
    """Render blocks as plain text, retaining list markers."""
    rendered = []
    for block in layout["blocks"]:
        if block["type"] in {"bullet", "numbered_item"}:
            rendered.append(f"{block['marker']} {block['text']}")
        else:
            rendered.append(block["text"])
    return "\n\n".join(rendered)


def layout_to_markdown(layout: dict) -> str:
    """Render headings and list items as Markdown."""
    rendered = []
    for block in layout["blocks"]:
        if block["type"] == "heading":
            rendered.append(f"## {block['text']}")
        elif block["type"] == "bullet":
            rendered.append(f"- {block['text']}")
        elif block["type"] == "numbered_item":
            marker = block.get("marker", "1.")
            if marker.endswith(")"):
                marker = marker[:-1] + "."
            rendered.append(f"{marker} {block['text']}")
        else:
            rendered.append(block["text"])
    return "\n\n".join(rendered)


def layout_to_json(layout: dict) -> str:
    """Serialize the structured layout as readable, Unicode-preserving JSON."""
    return json.dumps(layout, ensure_ascii=False, indent=2)
