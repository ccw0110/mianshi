from __future__ import annotations

import math
import re
from typing import Any


_CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff]")
FAILED_ANSWER_NOTICE = "⚠ 生成中断，已保留以上内容。"


def _has_saved_history(snapshot: dict[str, Any]) -> bool:
    return any(
        isinstance(item, dict) and item.get("id") is not None
        for item in snapshot.get("history", [])
    )


def _draft_is_navigable(snapshot: dict[str, Any]) -> bool:
    """Do not replace a useful answer with an empty just-started draft."""
    if not str(snapshot.get("draft_question", "")).strip():
        return False
    return bool(str(snapshot.get("draft_answer", "")).strip()) or not _has_saved_history(snapshot)


def revision_draft_target_id(snapshot: dict[str, Any]) -> Any:
    """Return the saved row currently being refreshed, if any.

    New snapshots carry ``draft_revision_of`` directly. Matching by stable
    ``turn_id`` keeps independently launched/older viewers compatible during
    a rolling update of the controller.
    """
    draft_question = str(snapshot.get("draft_question", "")).strip()
    if not draft_question:
        return None
    explicit = snapshot.get("draft_revision_of")
    draft_turn_id = str(snapshot.get("draft_turn_id", "")).strip()
    for item in snapshot.get("history", []):
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        if explicit is not None and item.get("id") == explicit:
            return item["id"]
        if draft_turn_id and str(item.get("turn_id", "")).strip() == draft_turn_id:
            return item["id"]
    return None


def snapshot_navigation_items(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Return lightweight cursor rows in the same order shown by the overlay."""
    items: list[dict[str, Any]] = []
    draft_question = str(snapshot.get("draft_question", "")).strip()
    revision_target = revision_draft_target_id(snapshot)
    if draft_question and revision_target is None and _draft_is_navigable(snapshot):
        items.append(
            {
                "id": "draft",
                "question": draft_question,
                "generating": True,
                "failed": False,
            }
        )
    for item in snapshot.get("history", []):
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        revising = revision_target == item["id"]
        items.append(
            {
                "id": item["id"],
                "question": (
                    draft_question
                    if revising
                    else str(item.get("question", "")).strip()
                )
                or "未命名问题",
                "generating": revising,
                "revising": revising,
                "failed": bool(item.get("failed")),
            }
        )
    return items


def navigable_snapshot_ids(snapshot: dict[str, Any]) -> list[Any]:
    """Return the desktop cursor order: draft/latest first, older answers below."""
    return [item["id"] for item in snapshot_navigation_items(snapshot)]


def resolve_overlay_selection(
    snapshot: dict[str, Any],
    selected_id: Any,
    follow_latest: bool,
) -> Any:
    ids = navigable_snapshot_ids(snapshot)
    if not ids:
        return None
    if follow_latest or selected_id not in ids:
        return ids[0]
    return selected_id


def move_overlay_selection(
    snapshot: dict[str, Any],
    selected_id: Any,
    offset: int,
) -> Any:
    ids = navigable_snapshot_ids(snapshot)
    if not ids:
        return None
    current = resolve_overlay_selection(snapshot, selected_id, follow_latest=False)
    index = ids.index(current)
    return ids[max(0, min(len(ids) - 1, index + offset))]


def selected_snapshot_item(snapshot: dict[str, Any], selected_id: Any) -> dict[str, Any] | None:
    if selected_id == "draft" and _draft_is_navigable(snapshot):
        return {
            "id": "draft",
            "time": "生成中",
            "question": str(snapshot.get("draft_question", "")),
            "answer": str(snapshot.get("draft_answer", "")),
            "origin": str(snapshot.get("draft_origin", "asr")),
            "generating": True,
        }
    for item in snapshot.get("history", []):
        if isinstance(item, dict) and item.get("id") == selected_id:
            if revision_draft_target_id(snapshot) == selected_id:
                # Keep the useful first-pass answer visible until the refreshed
                # stream has produced text, then reveal that stream in-place.
                draft_answer = str(snapshot.get("draft_answer", ""))
                return {
                    **item,
                    "question": str(snapshot.get("draft_question", ""))
                    or str(item.get("question", "")),
                    "answer": draft_answer or str(item.get("answer", "")),
                    "generating": True,
                    "revising": True,
                }
            return {**item, "generating": False}
    return None


def compact_answer_text(text: str) -> str:
    """Keep paragraphs readable without spending vertical space on repeated blanks."""
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"\n[ \t]*\n+", "\n", normalized)


def answer_text_for_display(item: dict[str, Any]) -> str:
    """Format a saved answer without mistaking a retained partial for complete output."""
    answer = compact_answer_text(str(item.get("answer", "")))
    if item.get("failed"):
        return f"{answer}\n{FAILED_ANSWER_NOTICE}" if answer else FAILED_ANSWER_NOTICE
    return answer


def cue_answer_text(text: str, *, max_points: int = 3) -> str:
    """Condense long prose into a glanceable spoken opener and cue points.

    Code is intentionally left untouched: dropping lines from an implementation
    would be much worse than requiring a little scrolling. Short answers also
    remain verbatim, because they already fit the overlay comfortably.
    """
    value = compact_answer_text(text)
    if len(value) <= 160 or "```" in value or max_points <= 0:
        return value

    raw_segments = re.split(r"(?<=[。！？!?；;])\s*|\n+", value)
    segments: list[str] = []
    for raw in raw_segments:
        segment = re.sub(r"^(?:[-*•·]|\d+[.、])\s*", "", raw.strip())
        if segment and segment not in segments:
            segments.append(segment)
    if len(segments) <= max_points + 1:
        return value

    opener = segments[0]
    points = segments[1 : max_points + 1]
    return opener + "\n\n" + "\n".join(f"• {point}" for point in points)


def _visual_units(text: str) -> float:
    units = 0.0
    for character in text:
        if _CJK_RE.match(character):
            units += 1.0
        elif character.isspace():
            units += 0.35
        elif character.isupper():
            units += 0.68
        else:
            units += 0.56
    return units


def choose_answer_font_size(
    text: str,
    width_px: int,
    height_px: int,
    *,
    minimum: int = 12,
    maximum: int = 14,
) -> int:
    """Choose the largest practical answer font for the available overlay area.

    The estimate deliberately leaves a little breathing room. The text widget still
    supports wheel/trackpad scrolling for exceptionally long answers.
    """
    if minimum > maximum:
        minimum, maximum = maximum, minimum
    value = compact_answer_text(text)
    if not value or width_px <= 0 or height_px <= 0:
        return maximum

    logical_lines = value.split("\n")
    for size in range(maximum, minimum - 1, -1):
        # Tk uses point sizes; this conservative conversion behaves well at the
        # common Windows 100%-150% display scales and for mixed Chinese/English.
        average_unit_width = max(1.0, size * 1.12)
        units_per_line = max(8.0, width_px / average_unit_width)
        display_lines = 0
        for line in logical_lines:
            display_lines += max(1, math.ceil(_visual_units(line) / units_per_line))
        line_height = size * 1.72
        paragraph_allowance = max(0, len(logical_lines) - 1) * min(3.0, size * 0.2)
        if display_lines * line_height + paragraph_allowance <= height_px * 0.96:
            return size
    return minimum
