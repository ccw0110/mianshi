from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping


DEFAULT_MAX_HOTWORD_CHARS = 1_200
DEFAULT_MAX_HOTWORD_TERMS = 96
DEFAULT_MAX_PROJECT_TOPICS = 32
DEFAULT_MAX_ALIASES_PER_TOPIC = 4

_SPEC_SEPARATOR_RE = re.compile(r"[,，;；\s]+")


def _clean_term(value: object, *, max_chars: int = 80) -> str:
    if not isinstance(value, str):
        return ""
    term = " ".join(unicodedata.normalize("NFKC", value).replace("\x00", "").split())
    term = term.strip()
    # An overlong label is malformed index metadata, not a useful ASR term.
    # Skip it whole instead of creating a truncated project alias that may no
    # longer identify the same project.
    return term if len(term) <= max_chars else ""


def _dedupe_key(term: str) -> str:
    return unicodedata.normalize("NFKC", term).casefold()


def _specification_terms(specification: str) -> tuple[str, ...]:
    """Split the existing free-form hotword syntax without losing ``a=b`` rules."""

    return tuple(
        term
        for raw in _SPEC_SEPARATOR_RE.split(specification or "")
        if (term := _clean_term(raw))
    )


def _topic_field(topic: object, name: str, default: object = ()) -> object:
    if isinstance(topic, Mapping):
        return topic.get(name, default)
    return getattr(topic, name, default)


def _iter_topics(project_topics: object) -> Iterable[tuple[object, object | None]]:
    if isinstance(project_topics, Mapping):
        yield from project_topics.items()
        return
    if isinstance(project_topics, Iterable) and not isinstance(project_topics, (str, bytes)):
        for topic in project_topics:
            yield None, topic


def project_hotword_terms(
    project_topics: object,
    *,
    max_topics: int = DEFAULT_MAX_PROJECT_TOPICS,
    max_aliases_per_topic: int = DEFAULT_MAX_ALIASES_PER_TOPIC,
) -> tuple[str, ...]:
    """Return canonical project names and a bounded number of persisted aliases.

    The input deliberately accepts both dataclass objects and mapping payloads so
    this module remains independent from the knowledge-index implementation.
    Canonical names are emitted before aliases, ensuring the most useful terms
    survive the final character limit.
    """

    if max_topics <= 0:
        return ()

    names: list[str] = []
    aliases_by_topic: list[tuple[str, ...]] = []
    for mapping_name, topic in _iter_topics(project_topics):
        if len(names) >= max_topics:
            break
        name = _clean_term(_topic_field(topic, "name", mapping_name or ""))
        if not name:
            continue
        names.append(name)

        raw_aliases = _topic_field(topic, "aliases", ())
        if isinstance(raw_aliases, str):
            raw_aliases = (raw_aliases,)
        if not isinstance(raw_aliases, Iterable):
            raw_aliases = ()
        aliases_by_topic.append(
            tuple(
                alias
                for raw in raw_aliases
                if (alias := _clean_term(raw))
            )[: max(0, max_aliases_per_topic)]
        )

    # Prefer every canonical project name before spending the budget on aliases.
    candidates = names + [alias for aliases in aliases_by_topic for alias in aliases]
    result: list[str] = []
    seen: set[str] = set()
    for term in candidates:
        key = _dedupe_key(term)
        if key in seen:
            continue
        seen.add(key)
        result.append(term)
    return tuple(result)


def build_asr_hotwords(
    domain_terms: str,
    custom_terms: str,
    project_topics: object = (),
    *,
    max_chars: int = DEFAULT_MAX_HOTWORD_CHARS,
    max_terms: int = DEFAULT_MAX_HOTWORD_TERMS,
) -> str:
    """Build one deterministic, deduplicated and length-bounded ASR corpus.

    No network or model call is performed.  User corrections keep the existing
    ``wrong=right`` syntax, while indexed project names and aliases are appended
    from local index metadata.
    """

    if max_chars <= 0 or max_terms <= 0:
        return ""

    candidates = (
        *_specification_terms(domain_terms),
        *_specification_terms(custom_terms),
        *project_hotword_terms(project_topics),
    )
    selected: list[str] = []
    seen: set[str] = set()
    used_chars = 0
    for term in candidates:
        key = _dedupe_key(term)
        if not key or key in seen:
            continue
        added_chars = len(term) + (1 if selected else 0)
        if used_chars + added_chars > max_chars:
            continue
        selected.append(term)
        seen.add(key)
        used_chars += added_chars
        if len(selected) >= max_terms:
            break
    return " ".join(selected)
