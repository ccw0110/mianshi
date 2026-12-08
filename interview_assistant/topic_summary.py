from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProjectTopicSummary:
    """Small, presentation-only view of one normalized project topic."""

    name: str
    aliases: tuple[str, ...]
    sources: tuple[str, ...]
    display_order: int = 0


def indexable_documents(
    documents: Iterable[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Reject an all-empty upload so it cannot erase a working index."""

    usable = tuple((name, text) for name, text in documents if text.strip())
    if not usable:
        raise ValueError(
            "所有文件都未提取到文本，原有索引已保留。扫描版 PDF 请先做 OCR。"
        )
    return usable


def _clean_label(value: object) -> str:
    """Return one safe UI line without exposing paths or document contents."""

    if value is None:
        return ""
    text = " ".join(str(value).replace("\x00", "").split()).strip()
    if not text:
        return ""
    # Uploaded-file sources normally are already base names.  Keeping only the
    # final component also prevents an index made by an older version from
    # exposing the user's local directory in the sidebar.
    if "/" in text or "\\" in text:
        text = Path(text.replace("\\", "/")).name
    return text[:160]


def _field(value: object, *names: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        for name in names:
            if name in value:
                return value[name]
        return default
    for name in names:
        try:
            candidate = getattr(value, name)
        except (AttributeError, TypeError):
            continue
        return candidate
    return default


def _read_collection(owner: object, *names: str) -> object:
    value = _field(owner, *names, default=())
    if callable(value):
        try:
            value = value()
        except Exception:
            # Index metadata is a convenience surface.  A malformed legacy
            # payload must never prevent the interview controller from opening.
            return ()
    return value or ()


def _as_values(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return list(value.keys())
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _unique_labels(values: object) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in _as_values(values):
        if not isinstance(value, str):
            value = _field(value, "name", "filename", "source", "title", default="")
        label = _clean_label(value)
        folded = label.casefold()
        if label and folded not in seen:
            seen.add(folded)
            result.append(label)
    return tuple(result)


def _positive_display_order(value: object) -> int | None:
    """Coerce persisted mapping values without accepting booleans or fractions."""

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed > 0 else None
    return None


def document_sources(knowledge_base: object) -> tuple[str, ...]:
    """Read persisted source names, falling back to the indexed chunks."""

    explicit = _read_collection(
        knowledge_base,
        "document_sources",
        "indexed_sources",
        "sources",
    )
    sources = _unique_labels(explicit)
    if sources:
        return sources

    chunks = _read_collection(knowledge_base, "chunks")
    return _unique_labels(_field(chunk, "source", "filename", default="") for chunk in _as_values(chunks))


def project_topic_summaries(knowledge_base: object) -> tuple[ProjectTopicSummary, ...]:
    """Adapt dict/dataclass topic metadata to a stable front-end shape.

    The knowledge layer may expose ``project_topics`` as a property or a
    no-argument method.  Mapping payloads keyed by canonical name are accepted
    as well, which keeps the UI compatible with old and newly-built indexes.
    """

    raw_topics = _read_collection(knowledge_base, "project_topics", "topics")
    if isinstance(raw_topics, Mapping):
        topic_items: list[tuple[object, object]] = list(raw_topics.items())
    else:
        topic_items = [(None, item) for item in _as_values(raw_topics)]

    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for mapping_name, topic in topic_items:
        name = _clean_label(
            _field(
                topic,
                "name",
                "title",
                "canonical_name",
                "canonical",
                default=mapping_name,
            )
        )
        if not name:
            continue
        key = name.casefold()
        explicit_display_order = _positive_display_order(
            _field(topic, "display_order", default=None)
        )
        if key not in merged:
            # Old indexes do not expose display_order.  Their iterable order was
            # already stable, so use the next unique topic position as a safe
            # 1-based compatibility value.
            merged[key] = {
                "name": name,
                "aliases": [],
                "sources": [],
                "display_order": explicit_display_order or len(order) + 1,
                "explicit_display_order": explicit_display_order is not None,
                "input_order": len(order) + 1,
            }
            order.append(key)
        elif explicit_display_order is not None:
            existing = merged[key]
            if (
                not existing["explicit_display_order"]
                or explicit_display_order < existing["display_order"]
            ):
                existing["display_order"] = explicit_display_order
                existing["explicit_display_order"] = True

        aliases = _unique_labels(
            _field(topic, "aliases", "alias_names", "variants", default=())
        )
        sources = _unique_labels(
            _field(topic, "sources", "source_files", "documents", default=())
        )
        merged[key]["aliases"].extend(aliases)
        merged[key]["sources"].extend(sources)

    summaries: list[ProjectTopicSummary] = []
    explicit_orders = [merged[key]["display_order"] for key in order]
    has_complete_backend_order = (
        all(merged[key]["explicit_display_order"] for key in order)
        and sorted(explicit_orders) == list(range(1, len(order) + 1))
    )
    if has_complete_backend_order:
        ordered_keys = sorted(order, key=lambda key: merged[key]["display_order"])
    else:
        # Partially upgraded or hand-written mapping payloads can contain gaps,
        # duplicates or only some display_order fields.  Treat the whole payload
        # as legacy so the UI still shows an unambiguous 1, 2, 3 sequence.
        ordered_keys = order

    for fallback_display_order, key in enumerate(ordered_keys, start=1):
        item = merged[key]
        name = item["name"]
        aliases = tuple(
            alias
            for alias in _unique_labels(item["aliases"])
            if alias.casefold() != name.casefold()
        )
        sources = _unique_labels(item["sources"])
        summaries.append(
            ProjectTopicSummary(
                name=name,
                aliases=aliases,
                sources=sources,
                display_order=(
                    item["display_order"]
                    if has_complete_backend_order
                    else fallback_display_order
                ),
            )
        )
    return tuple(summaries)


def escape_markdown_label(value: str) -> str:
    """Escape user-controlled file/topic names used in Streamlit markdown."""

    escaped = value.replace("\\", "\\\\")
    for marker in ("`", "*", "_", "{", "}", "[", "]", "<", ">", "(", ")", "#", "+", "-", ".", "!", "|"):
        escaped = escaped.replace(marker, f"\\{marker}")
    return escaped
