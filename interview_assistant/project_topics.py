from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence


INDEX_VERSION = 4


class ChunkLike(Protocol):
    text: str
    source: str
    chunk_id: int


@dataclass(frozen=True, order=True)
class ChunkReference:
    source: str
    chunk_id: int


@dataclass(frozen=True)
class DocumentSource:
    """Small, non-sensitive description of one indexed input document."""

    name: str
    chunk_count: int
    fingerprint: str


@dataclass(frozen=True)
class ProjectTopic:
    """A conservatively identified project shared by one or more documents."""

    topic_id: str
    name: str
    display_order: int
    aliases: tuple[str, ...]
    sources: tuple[str, ...]
    references: tuple[ChunkReference, ...]
    fingerprint: str


@dataclass(frozen=True)
class ProjectTopicMatch:
    """An explicit project-name match; uncertain fuzzy matches are not returned."""

    topic: ProjectTopic
    matched_alias: str
    score: float


@dataclass(frozen=True)
class _TopicCandidate:
    signature: str
    name: str
    aliases: tuple[str, ...]
    source: str
    line_index: int


_ORDINAL = r"[0-9〇零一二三四五六七八九十百]+"
_NUMBERED_PROJECT_RE = re.compile(
    rf"^项目\s*(?P<ordinal>{_ORDINAL})\s*[.\u3001．:：)）\-—]?\s*(?P<title>.+)$",
    re.IGNORECASE,
)
_NAMED_PROJECT_RE = re.compile(
    r"^项目(?:名称|名)?\s*[:：]\s*(?P<title>.+)$", re.IGNORECASE
)
_ORDINAL_HEADING_RE = re.compile(
    rf"^(?P<ordinal>{_ORDINAL})\s*[.\u3001．:：)）\-—]\s*(?P<title>.+)$"
)
_PROJECT_FILE_RE = re.compile(
    r"^(?P<title>.{2,60}?项目)(?:[-_·\s]*(?:手稿|补充(?:资料|材料)?|资料))?$",
    re.IGNORECASE,
)

_RESUME_FILENAME_RE = re.compile(r"(?:简历|resume|curriculum[\s_-]*vitae|(?:^|[\s_.-])cv(?:[\s_.-]|$))", re.IGNORECASE)
_SUPPLEMENT_FILENAME_RE = re.compile(
    r"(?:手稿|补充|面试准备|项目资料|project[\s_-]*notes?|(?:^|[\s_.-])notes?(?:[\s_.-]|$))",
    re.IGNORECASE,
)

_GENERIC_PROJECT_HEADINGS = (
    "项目经历",
    "项目经验",
    "项目背景",
    "项目介绍",
    "项目概述",
    "项目全景",
    "项目时间线",
    "项目成果",
    "项目职责",
    "项目难点",
    "项目架构",
    "项目技术架构",
    "项目手稿",
    "项目资料",
    "关联项目",
    "客户项目",
    "这个项目",
    "该项目",
    "所有项目",
)
_SECTION_BOUNDARIES = {
    "基本信息",
    "补充问答",
    "工作经历",
    "教育经历",
    "教育背景",
    "核心技能",
    "专业技能",
    "个人优势",
    "自我评价",
    "证书奖项",
}

_DECLARED_ALIASES_RE = re.compile(
    r"(?m)^\s*>\s*别名\s*[：:]\s*(?P<aliases>.+?)\s*$"
)
_PROJECT_SCOPE_RE = re.compile(
    r"项目|经历|负责|做过|架构|难点|成果|效果|实现|部署|选型|迁移|升级|复盘|技术",
    re.IGNORECASE,
)
_SUPPLEMENT_WORDS_RE = re.compile(
    r"(?:[-—_·\s]*(?:手稿|补充(?:材料|资料)?|资料|说明)"
    r"(?:[-—_·\s]*面试准备(?:版)?(?:\s*v?\d+(?:\.\d+)*)?)?)$",
    re.IGNORECASE,
)
_DATE_SUFFIX_RE = re.compile(
    r"\s+(?:19|20)\d{2}(?:[./-]\d{1,2})?\s*"
    r"(?:[-~至—]\s*(?:(?:19|20)\d{2}(?:[./-]\d{1,2})?|至今))?\s*$",
    re.IGNORECASE,
)
_ROLE_SUFFIX_RE = re.compile(
    r"\s*[（(](?:项目)?(?:负责人|开发|实施|顾问|架构|数据分析|agent\s*开发)[^）)]*[）)]\s*$",
    re.IGNORECASE,
)


def _sha256_json(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strip_markdown(value: str) -> str:
    value = re.sub(r"^\s{0,3}#{1,6}\s*", "", value)
    value = re.sub(r"^\s*(?:[-*+]\s+|>\s*)", "", value)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    return value.strip()


def _clean_title(value: str, *, remove_supplement: bool) -> str:
    value = _strip_markdown(unicodedata.normalize("NFKC", value))
    value = re.sub(
        rf"^项目\s*{_ORDINAL}\s*[.\u3001．:：)）\-—]?\s*", "", value
    )
    value = re.sub(rf"^{_ORDINAL}\s*[.\u3001．:：)）\-—]\s*", "", value)
    # A resume commonly places role and dates after a vertical bar.  They are
    # useful chunk text, but are not part of the project's identity.
    value = re.split(r"\s*[|｜]\s*", value, maxsplit=1)[0]
    value = re.sub(
        rf"\s*[★☆]+\s*(?:第?{_ORDINAL}\s*)?主打(?:项目)?\s*$", "", value
    )
    value = _DATE_SUFFIX_RE.sub("", value)
    value = _ROLE_SUFFIX_RE.sub("", value)
    if remove_supplement:
        value = _SUPPLEMENT_WORDS_RE.sub("", value)
    return re.sub(r"\s+", " ", value).strip(" -—_:：,，.;；。/\\")


def _signature(value: str) -> str:
    value = _clean_title(value, remove_supplement=True).casefold()
    value = re.sub(r"项目", "", value)
    return re.sub(r"[^0-9a-z一-鿿+#]+", "", value)


def _match_form(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^0-9a-z一-鿿+#]+", "", value)


def _is_safe_identity(signature: str) -> bool:
    chinese_count = len(re.findall(r"[一-鿿]", signature))
    return chinese_count >= 2 or len(signature) >= 4


def _is_generic_title(title: str) -> bool:
    compact = _match_form(title)
    if not compact:
        return True
    if compact.startswith("附录") or "跨项目通用" in compact:
        return True
    if "项目手稿" in compact and (
        "面试准备" in compact or compact.endswith("项目手稿")
    ):
        return True
    return any(compact.startswith(_match_form(item)) for item in _GENERIC_PROJECT_HEADINGS)


def _candidate_from_title(
    raw_title: str, source: str, line_index: int
) -> _TopicCandidate | None:
    raw_alias = _clean_title(raw_title, remove_supplement=False)
    name = _clean_title(raw_title, remove_supplement=True)
    signature = _signature(name)
    if (
        not name
        or len(name) > 90
        or _is_generic_title(name)
        or not _is_safe_identity(signature)
    ):
        return None

    aliases = {name, raw_alias}
    # "陕汽项目" may naturally be spoken as "陕汽".  Only derive this
    # alias when 项目 is a terminal generic suffix; never shorten a descriptive
    # name such as "陕重汽器件物料智能治理", which could collide with
    # another project for the same customer.
    if name.endswith("项目"):
        short_alias = name[: -len("项目")].strip()
        if _is_safe_identity(_signature(short_alias)):
            aliases.add(short_alias)
    return _TopicCandidate(
        signature=signature,
        name=name,
        aliases=tuple(sorted((item for item in aliases if item), key=lambda x: (-len(x), x))),
        source=source,
        line_index=line_index,
    )


def _extract_candidates(text: str, source: str) -> list[_TopicCandidate]:
    candidates: list[_TopicCandidate] = []
    for line_index, raw_line in enumerate(text.splitlines()):
        if not raw_line.strip() or raw_line.lstrip().startswith("|"):
            continue
        markdown_match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$", raw_line)
        heading_level = len(markdown_match.group(1)) if markdown_match else 0
        line = _strip_markdown(raw_line)
        if not line or len(line) > 140:
            continue

        title: str | None = None
        match = _NUMBERED_PROJECT_RE.match(line)
        if match:
            title = match.group("title")
        else:
            match = _NAMED_PROJECT_RE.match(line)
            if match:
                title = match.group("title")
            elif heading_level:
                ordinal_match = _ORDINAL_HEADING_RE.match(line)
                if ordinal_match and heading_level <= 2:
                    title = ordinal_match.group("title")
                elif "项目" in line and heading_level <= 3:
                    title = line
            elif "项目" in line and not re.search(r"[，,。；;！？!?：:]", line):
                # A standalone short line such as "陕汽项目" is a useful
                # heading.  Sentences merely mentioning a project are intentionally
                # ignored to keep topic creation conservative.
                title = line

        if title is None:
            continue
        candidate = _candidate_from_title(title, source, line_index)
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _declared_aliases(text: str) -> tuple[str, ...]:
    """Read aliases declared by the canonical interview knowledge schema."""

    aliases: set[str] = set()
    for match in _DECLARED_ALIASES_RE.finditer(text):
        for raw_alias in re.split(r"[;；,，、]", match.group("aliases")):
            alias = _clean_title(raw_alias, remove_supplement=False)
            if alias and alias != "无" and _is_safe_identity(_signature(alias)):
                aliases.add(alias)
    return tuple(sorted(aliases, key=lambda item: (-len(_match_form(item)), item)))


def _filename_candidate(source: str) -> _TopicCandidate | None:
    stem = Path(source).stem
    if any(marker in stem for marker in ("简历", "面试准备", "项目手稿汇总")):
        return None
    match = _PROJECT_FILE_RE.match(unicodedata.normalize("NFKC", stem))
    if not match:
        return None
    return _candidate_from_title(stem, source, -1)


def _resume_source_score(source: str, chunks: Sequence[ChunkLike]) -> int:
    """Score whether a document is the authoritative resume.

    Upload order breaks ties.  Project manuscripts are deliberately excluded:
    they may repeat the same headings in a different editorial order and must
    only enrich the resume topics, never renumber them.
    """

    name = Path(source).name
    if _SUPPLEMENT_FILENAME_RE.search(name):
        return 0
    text = "\n".join(chunk.text for chunk in chunks)
    score = 0
    if _RESUME_FILENAME_RE.search(name):
        score += 100
    section_hits = sum(
        marker in text
        for marker in (
            "项目经历",
            "工作经历",
            "教育经历",
            "教育背景",
            "专业技能",
            "核心技能",
            "自我评价",
        )
    )
    score += section_hits * 10
    # A lone “项目经历” heading is still substantially more resume-shaped
    # than an unlabelled project note.
    if "项目经历" in text or "项目经验" in text:
        score += 20
    return score


def _ordered_topic_signatures(
    *,
    chunks_by_source: dict[str, list[ChunkLike]],
    candidates_by_source: dict[str, list[_TopicCandidate]],
) -> tuple[str, ...]:
    """Return resume-first project identity order with a stable fallback."""

    source_names = list(chunks_by_source)
    scored_sources = [
        (_resume_source_score(source, chunks_by_source[source]), -index, source)
        for index, source in enumerate(source_names)
    ]
    primary_source = ""
    if scored_sources:
        best_score, _, candidate = max(scored_sources)
        if best_score > 0:
            primary_source = candidate

    ordered: list[str] = []
    seen: set[str] = set()

    def append_source(source: str) -> None:
        for item in candidates_by_source.get(source, ()):
            if item.signature in seen:
                continue
            seen.add(item.signature)
            ordered.append(item.signature)

    if primary_source:
        append_source(primary_source)
    # Topics absent from the resume are retained after its authoritative list.
    # With no recognizable resume this is the deterministic upload/document
    # order and first occurrence within each document.
    for source in source_names:
        append_source(source)
    return tuple(ordered)


def project_heading_offsets(text: str, source: str) -> tuple[int, ...]:
    """Return conservative top-level project heading offsets in a document.

    The indexer uses these boundaries before ordinary overlapping chunking so
    that a transition between two projects never becomes one shared v2 chunk.
    """

    offsets: list[int] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        if _extract_candidates(line.rstrip("\r\n"), source):
            offsets.append(offset)
        offset += len(line)
    return tuple(dict.fromkeys(offsets))


def _last_boundary_line(text: str) -> int:
    boundary = -1
    for line_index, raw_line in enumerate(text.splitlines()):
        line = _strip_markdown(raw_line)
        if _match_form(line) in {_match_form(item) for item in _SECTION_BOUNDARIES}:
            boundary = line_index
    return boundary


def _topic_fingerprint(
    *,
    name: str,
    display_order: int,
    aliases: Sequence[str],
    sources: Sequence[str],
    references: Sequence[ChunkReference],
    chunks_by_reference: dict[ChunkReference, ChunkLike],
) -> str:
    return _sha256_json(
        {
            "name": name,
            "display_order": display_order,
            "aliases": sorted(aliases),
            "sources": sorted(sources),
            "chunks": [
                {
                    "source": reference.source,
                    "chunk_id": reference.chunk_id,
                    "text_hash": hashlib.sha256(
                        chunks_by_reference[reference].text.encode("utf-8")
                    ).hexdigest(),
                }
                for reference in references
                if reference in chunks_by_reference
            ],
        }
    )


def derive_project_topics(chunks: Sequence[ChunkLike]) -> tuple[ProjectTopic, ...]:
    """Derive project sections using headings and exact normalized identities.

    No model or network call is involved.  Exact signatures merge cross-file
    supplements, while near names remain separate to avoid confidently routing a
    follow-up to the wrong project.
    """

    chunks_by_source: dict[str, list[ChunkLike]] = defaultdict(list)
    chunk_order: dict[ChunkReference, int] = {}
    chunks_by_reference: dict[ChunkReference, ChunkLike] = {}
    for order, chunk in enumerate(chunks):
        chunks_by_source[chunk.source].append(chunk)
        reference = ChunkReference(chunk.source, chunk.chunk_id)
        chunk_order.setdefault(reference, order)
        chunks_by_reference.setdefault(reference, chunk)

    names: dict[str, set[str]] = defaultdict(set)
    aliases: dict[str, set[str]] = defaultdict(set)
    sources: dict[str, set[str]] = defaultdict(set)
    references: dict[str, set[ChunkReference]] = defaultdict(set)
    candidates_by_source: dict[str, list[_TopicCandidate]] = defaultdict(list)

    for source, source_chunks in chunks_by_source.items():
        source_chunks.sort(key=lambda chunk: (chunk.chunk_id, chunk_order[ChunkReference(chunk.source, chunk.chunk_id)]))
        candidates_by_chunk: list[list[_TopicCandidate]] = [
            _extract_candidates(chunk.text, source) for chunk in source_chunks
        ]
        if not any(candidates_by_chunk):
            fallback = _filename_candidate(source)
            if fallback is not None:
                candidates_by_chunk[0] = [fallback]

        candidates_by_source[source].extend(
            candidate
            for chunk_candidates in candidates_by_chunk
            for candidate in chunk_candidates
        )

        current_signature: str | None = None
        for chunk, chunk_candidates in zip(source_chunks, candidates_by_chunk):
            reference = ChunkReference(chunk.source, chunk.chunk_id)
            boundary_line = _last_boundary_line(chunk.text)
            if chunk_candidates:
                chunk_signatures = {candidate.signature for candidate in chunk_candidates}
                declared_aliases = (
                    _declared_aliases(chunk.text)
                    if len(chunk_signatures) == 1
                    else ()
                )
                for candidate in chunk_candidates:
                    names[candidate.signature].add(candidate.name)
                    aliases[candidate.signature].update(candidate.aliases)
                    aliases[candidate.signature].update(declared_aliases)
                    sources[candidate.signature].add(candidate.source)
                    references[candidate.signature].add(reference)
                last_candidate = chunk_candidates[-1]
                current_signature = last_candidate.signature
                if boundary_line > last_candidate.line_index:
                    current_signature = None
            elif boundary_line >= 0:
                current_signature = None
            elif current_signature is not None:
                sources[current_signature].add(source)
                references[current_signature].add(reference)

    ordered_signatures = _ordered_topic_signatures(
        chunks_by_source=chunks_by_source,
        candidates_by_source=candidates_by_source,
    )
    # ``names`` should be covered by candidate occurrences, but keep a stable
    # defensive tail for malformed/custom ChunkLike providers.
    ordered_signatures = tuple(
        [*ordered_signatures, *(signature for signature in sorted(names) if signature not in ordered_signatures)]
    )
    topics: list[ProjectTopic] = []
    for display_order, signature in enumerate(ordered_signatures, start=1):
        # Prefer a clean, descriptive label.  Names only differ here by the
        # generic word 项目 or harmless formatting because signatures must be
        # exactly equal before merging.
        name = max(names[signature], key=lambda item: (len(_match_form(item)), len(item), item))
        topic_aliases = set(aliases[signature])
        topic_aliases.add(name)
        ordered_aliases = tuple(
            [name]
            + sorted(
                (item for item in topic_aliases if item != name),
                key=lambda item: (-len(_match_form(item)), item),
            )
        )
        ordered_references = tuple(
            sorted(
                references[signature],
                key=lambda reference: (
                    chunk_order.get(reference, 2**31),
                    reference.source,
                    reference.chunk_id,
                ),
            )
        )
        topic_sources = tuple(sorted(sources[signature], key=lambda item: (item.casefold(), item)))
        fingerprint = _topic_fingerprint(
            name=name,
            display_order=display_order,
            aliases=ordered_aliases,
            sources=topic_sources,
            references=ordered_references,
            chunks_by_reference=chunks_by_reference,
        )
        topics.append(
            ProjectTopic(
                topic_id=f"project-{hashlib.sha256(signature.encode('utf-8')).hexdigest()[:16]}",
                name=name,
                display_order=display_order,
                aliases=ordered_aliases,
                sources=topic_sources,
                references=ordered_references,
                fingerprint=fingerprint,
            )
        )
    return tuple(topics)


def derive_document_sources(
    chunks: Sequence[ChunkLike], source_names: Iterable[str] = ()
) -> tuple[DocumentSource, ...]:
    grouped: dict[str, list[ChunkLike]] = defaultdict(list)
    for name in source_names:
        grouped[str(name)]
    for chunk in chunks:
        grouped[chunk.source].append(chunk)

    documents: list[DocumentSource] = []
    for source in sorted(grouped, key=lambda item: (item.casefold(), item)):
        source_chunks = sorted(grouped[source], key=lambda chunk: chunk.chunk_id)
        documents.append(
            DocumentSource(
                name=source,
                chunk_count=len(source_chunks),
                fingerprint=_sha256_json(
                    [
                        {"chunk_id": chunk.chunk_id, "text": chunk.text}
                        for chunk in source_chunks
                    ]
                ),
            )
        )
    return tuple(documents)


def index_fingerprint(chunks: Sequence[ChunkLike]) -> str:
    return _sha256_json(
        sorted(
            (
                {"source": chunk.source, "chunk_id": chunk.chunk_id, "text": chunk.text}
                for chunk in chunks
            ),
            key=lambda item: (str(item["source"]).casefold(), int(item["chunk_id"])),
        )
    )


def match_project_topic(
    text: str, topics: Sequence[ProjectTopic]
) -> ProjectTopicMatch | None:
    """Return only an unambiguous, explicit alias match.

    A project router must prefer no decision over silently switching projects.
    Similar spelling is therefore deliberately not sufficient.
    """

    query = _match_form(text)
    if not query:
        return None
    matches: list[tuple[int, ProjectTopic, str]] = []
    for topic in topics:
        for alias in topic.aliases:
            normalized_alias = _match_form(alias)
            if not _is_safe_identity(_signature(alias)) or normalized_alias not in query:
                continue
            matches.append((len(normalized_alias), topic, alias))

    if not matches:
        # Spoken interview questions often abbreviate a declared alias, for
        # example “玛氏项目” for “玛氏人员准入”. Accept only a unique alias
        # prefix and only when the question is explicitly project/experience
        # scoped. This keeps “玛氏是什么公司” and shared customers such as
        # “陕重汽项目” unbound.
        if _PROJECT_SCOPE_RE.search(text) is None:
            return None
        query_signature = _match_form(text).replace("项目", "")
        prefix_matches: list[tuple[int, ProjectTopic, str, str]] = []
        for topic in topics:
            topic_best: tuple[int, ProjectTopic, str, str] | None = None
            for alias in topic.aliases:
                alias_signature = _signature(alias)
                for end in range(len(alias_signature), 1, -1):
                    prefix = alias_signature[:end]
                    if not _is_safe_identity(prefix) or prefix not in query_signature:
                        continue
                    candidate = (end, topic, alias, prefix)
                    if topic_best is None or candidate[0] > topic_best[0]:
                        topic_best = candidate
                    break
            if topic_best is not None:
                prefix_matches.append(topic_best)
        if not prefix_matches:
            return None
        longest_prefix = max(length for length, _, _, _ in prefix_matches)
        finalists = [
            item for item in prefix_matches if item[0] == longest_prefix
        ]
        if len({topic.topic_id for _, topic, _, _ in finalists}) != 1:
            return None
        length, topic, alias, prefix = sorted(
            finalists, key=lambda item: item[2]
        )[0]
        score = min(0.95, 0.76 + length / max(len(_signature(alias)), 1) * 0.18)
        return ProjectTopicMatch(
            topic=topic,
            matched_alias=prefix,
            score=score,
        )
    longest = max(length for length, _, _ in matches)
    finalists = [item for item in matches if item[0] == longest]
    topic_ids = {topic.topic_id for _, topic, _ in finalists}
    if len(topic_ids) != 1:
        return None
    _, topic, alias = sorted(finalists, key=lambda item: item[2])[0]
    exact = query == _match_form(alias)
    score = 1.0 if exact else min(0.99, 0.82 + longest / max(len(query), 1) * 0.16)
    return ProjectTopicMatch(topic=topic, matched_alias=alias, score=score)


def _match_named_project_topics(
    text: str, topics: Sequence[ProjectTopic]
) -> tuple[ProjectTopicMatch, ...]:
    """Return every unambiguous project explicitly named in ``text``.

    ``match_project_topic`` intentionally keeps its historical single-result
    behaviour.  This companion matcher is for comparison questions such as
    ``"比较支付项目 A 和支付项目 B"``.  Ambiguous customer-only prefixes are
    discarded independently, so naming one clear project never causes a second
    similarly named project to be guessed.
    """

    query = _match_form(text)
    if not query:
        return ()

    # An alias can be declared by more than one topic in imperfect source
    # material.  Only aliases owned by exactly one topic are safe evidence.
    exact_entries: list[tuple[int, int, ProjectTopic, str]] = []
    exact_owners: dict[str, set[str]] = defaultdict(set)
    for topic in topics:
        for alias in topic.aliases:
            normalized_alias = _match_form(alias)
            if (
                not normalized_alias
                or not _is_safe_identity(_signature(alias))
                or normalized_alias not in query
            ):
                continue
            exact_owners[normalized_alias].add(topic.topic_id)
            exact_entries.append(
                (query.find(normalized_alias), len(normalized_alias), topic, alias)
            )

    best: dict[str, tuple[int, int, ProjectTopicMatch]] = {}
    for position, length, topic, alias in exact_entries:
        normalized_alias = _match_form(alias)
        if len(exact_owners[normalized_alias]) != 1:
            continue
        exact = query == normalized_alias
        score = 1.0 if exact else min(0.99, 0.82 + length / max(len(query), 1) * 0.16)
        candidate = (
            position,
            length,
            ProjectTopicMatch(topic=topic, matched_alias=alias, score=score),
        )
        previous = best.get(topic.topic_id)
        if previous is None or (length, -position, alias) > (
            previous[1],
            -previous[0],
            previous[2].matched_alias,
        ):
            best[topic.topic_id] = candidate

    if _PROJECT_SCOPE_RE.search(text) is not None:
        # Add unique spoken prefixes ("玛氏项目") for topics that did not
        # already receive an exact alias match.  Build an ownership map for all
        # matching prefixes first; a shared prefix such as "陕重汽" is never
        # allowed to select either of two projects.
        query_signature = query.replace("项目", "")
        prefix_entries: list[tuple[int, int, ProjectTopic, str, str]] = []
        prefix_owners: dict[str, set[str]] = defaultdict(set)
        for topic in topics:
            for alias in topic.aliases:
                alias_signature = _signature(alias)
                for end in range(len(alias_signature), 1, -1):
                    prefix = alias_signature[:end]
                    if not _is_safe_identity(prefix) or prefix not in query_signature:
                        continue
                    prefix_owners[prefix].add(topic.topic_id)
                    prefix_entries.append(
                        (
                            query_signature.find(prefix),
                            end,
                            topic,
                            alias,
                            prefix,
                        )
                    )

        exact_topic_ids = set(best)
        for position, length, topic, alias, prefix in prefix_entries:
            if topic.topic_id in exact_topic_ids or len(prefix_owners[prefix]) != 1:
                continue
            score = min(
                0.95,
                0.76 + length / max(len(_signature(alias)), 1) * 0.18,
            )
            candidate = (
                position,
                length,
                ProjectTopicMatch(
                    topic=topic,
                    matched_alias=prefix,
                    score=score,
                ),
            )
            previous = best.get(topic.topic_id)
            if previous is None or (length, -position, prefix) > (
                previous[1],
                -previous[0],
                previous[2].matched_alias,
            ):
                best[topic.topic_id] = candidate

    return tuple(
        item[2]
        for item in sorted(
            best.values(),
            key=lambda item: (
                item[0],
                item[2].topic.display_order,
                item[2].topic.topic_id,
            ),
        )
    )


_CHINESE_DIGITS = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _ordinal_number(value: str) -> int | None:
    value = unicodedata.normalize("NFKC", value).strip()
    if value.isdigit():
        number = int(value)
        return number if number > 0 else None
    if not value or any(character not in _CHINESE_DIGITS and character not in "十百" for character in value):
        return None
    total = 0
    current = 0
    for character in value:
        if character in _CHINESE_DIGITS:
            current = _CHINESE_DIGITS[character]
            continue
        unit = 10 if character == "十" else 100
        total += (current or 1) * unit
        current = 0
    number = total + current
    return number if number > 0 else None


_ABSOLUTE_PROJECT_ORDINAL_PATTERNS = (
    re.compile(rf"第\s*(?P<number>{_ORDINAL})\s*个?\s*项目"),
    # A bare “项目一” label is accepted, but ordinary phrases such as
    # “这个项目一开始……” and “项目一共有……” must not become project #1.
    re.compile(
        rf"项目\s*(?P<number>{_ORDINAL})"
        r"(?=$|[\s，,。.!！？?：:；;、)）]|的|是|做|用|负责|参与|主要|开发|设计|实现|技术|架构|背景|难点|成果|效果|结果|如何|怎么|为什么|有没有|有什么|哪些)"
    ),
)
_LAST_PROJECT_RE = re.compile(r"最后(?:一)?个项目")
_RELATIVE_PROJECT_RE = re.compile(r"(?P<direction>上|前|下|后)(?:一)?个项目")
_ELIDED_PROJECT_ORDINAL_RE = re.compile(
    rf"第\s*(?P<number>{_ORDINAL})\s*个?"
    r"(?=\s*(?:项目|、|和|与|及|跟|对比|比较))"
)


def has_project_ordinal_reference(text: str) -> bool:
    """Return whether text explicitly addresses a project by list position."""

    normalized = unicodedata.normalize("NFKC", text)
    return (
        any(pattern.search(normalized) for pattern in _ABSOLUTE_PROJECT_ORDINAL_PATTERNS)
        or _LAST_PROJECT_RE.search(normalized) is not None
        or _RELATIVE_PROJECT_RE.search(normalized) is not None
        or (
            "项目" in normalized
            and _ELIDED_PROJECT_ORDINAL_RE.search(normalized) is not None
        )
    )


def _resolve_project_ordinal_mentions(
    text: str,
    topics: Sequence[ProjectTopic],
    *,
    active_topic_id: str = "",
) -> tuple[tuple[int, ProjectTopicMatch], ...]:
    """Resolve all valid ordinal mentions and retain their spoken order."""

    normalized = unicodedata.normalize("NFKC", text)
    if not normalized.strip() or not topics:
        return ()

    ordered = sorted(
        topics,
        key=lambda topic: (topic.display_order, topic.name.casefold(), topic.topic_id),
    )
    by_order = {topic.display_order: topic for topic in ordered}
    if len(by_order) != len(ordered):
        return ()

    raw_mentions: list[tuple[int, int, str]] = []
    seen_spans: set[tuple[int, int, int]] = set()
    for pattern in _ABSOLUTE_PROJECT_ORDINAL_PATTERNS:
        for match in pattern.finditer(normalized):
            number = _ordinal_number(match.group("number"))
            if number is None:
                continue
            key = (match.start(), match.end(), number)
            if key not in seen_spans:
                seen_spans.add(key)
                raw_mentions.append((match.start(), number, match.group(0)))

    # Spoken comparisons frequently omit the first occurrence of "项目":
    # "第一个和第二个项目".  It is safe to recover those ordinals only
    # when the utterance contains project scope somewhere.
    if "项目" in normalized:
        for match in _ELIDED_PROJECT_ORDINAL_RE.finditer(normalized):
            number = _ordinal_number(match.group("number"))
            if number is None:
                continue
            if any(
                start <= match.start() < end and existing == number
                for start, end, existing in seen_spans
            ):
                continue
            seen_spans.add((match.start(), match.end(), number))
            raw_mentions.append((match.start(), number, match.group(0)))

    last_match = _LAST_PROJECT_RE.search(normalized)
    if last_match is not None:
        raw_mentions.append((last_match.start(), max(by_order), last_match.group(0)))

    active = next(
        (topic for topic in ordered if topic.topic_id == active_topic_id),
        None,
    )
    for relative_match in _RELATIVE_PROJECT_RE.finditer(normalized):
        if last_match is not None and (
            last_match.start() <= relative_match.start() < last_match.end()
        ):
            continue
        if active is None:
            return ()
        offset = -1 if relative_match.group("direction") in {"上", "前"} else 1
        raw_mentions.append(
            (
                relative_match.start(),
                active.display_order + offset,
                relative_match.group(0),
            )
        )

    if not raw_mentions:
        return ()
    # A partial comparison is more dangerous than no routing.  If any spoken
    # position is absent from the index, reject the whole ordinal resolution.
    if any(number not in by_order for _, number, _ in raw_mentions):
        return ()

    resolved: list[tuple[int, ProjectTopicMatch]] = []
    seen_topic_ids: set[str] = set()
    for position, number, label in sorted(raw_mentions, key=lambda item: item[0]):
        topic = by_order[number]
        if topic.topic_id in seen_topic_ids:
            continue
        seen_topic_ids.add(topic.topic_id)
        resolved.append(
            (
                position,
                ProjectTopicMatch(
                    topic=topic,
                    matched_alias=label,
                    score=0.96 if _RELATIVE_PROJECT_RE.fullmatch(label) else 0.98,
                ),
            )
        )
    return tuple(resolved)


def resolve_project_ordinals(
    text: str,
    topics: Sequence[ProjectTopic],
    *,
    active_topic_id: str = "",
) -> tuple[ProjectTopicMatch, ...]:
    """Resolve one or several explicit resume-order project references.

    Unlike :func:`resolve_project_ordinal`, this API deliberately supports
    comparison questions and keeps the order in which projects were mentioned.
    """

    return tuple(
        match
        for _, match in _resolve_project_ordinal_mentions(
            text,
            topics,
            active_topic_id=active_topic_id,
        )
    )


def resolve_project_ordinal(
    text: str,
    topics: Sequence[ProjectTopic],
    *,
    active_topic_id: str = "",
) -> ProjectTopicMatch | None:
    """Resolve an explicit ordinal project reference without a model call.

    Absolute ordinals use the persisted resume order. Relative ordinals are
    accepted only when there is an indexed active project. Any ambiguity,
    missing position, or out-of-range value deliberately returns no match.
    """

    matches = resolve_project_ordinals(
        text,
        topics,
        active_topic_id=active_topic_id,
    )
    return matches[0] if len(matches) == 1 else None


def match_project_topics(
    text: str,
    topics: Sequence[ProjectTopic],
    *,
    active_topic_id: str = "",
) -> tuple[ProjectTopicMatch, ...]:
    """Return all explicit name and ordinal project matches in spoken order."""

    named = _match_named_project_topics(text, topics)
    ordinal = _resolve_project_ordinal_mentions(
        text,
        topics,
        active_topic_id=active_topic_id,
    )
    if not ordinal:
        return named

    query = _match_form(text)
    normalized_text = unicodedata.normalize("NFKC", text)
    positioned: list[tuple[int, int, ProjectTopicMatch]] = []
    for match in named:
        position = query.find(_match_form(match.matched_alias))
        positioned.append((max(position, 0), 0, match))
    positioned.extend(
        (len(_match_form(normalized_text[:position])), 1, match)
        for position, match in ordinal
    )

    output: list[ProjectTopicMatch] = []
    seen: set[str] = set()
    for _, _, match in sorted(
        positioned,
        key=lambda item: (
            item[0],
            item[1],
            item[2].topic.display_order,
            item[2].topic.topic_id,
        ),
    ):
        if match.topic.topic_id in seen:
            continue
        seen.add(match.topic.topic_id)
        output.append(match)
    return tuple(output)


def topic_to_payload(topic: ProjectTopic) -> dict[str, object]:
    return {
        "topic_id": topic.topic_id,
        "name": topic.name,
        "display_order": topic.display_order,
        "aliases": list(topic.aliases),
        "sources": list(topic.sources),
        "references": [
            {"source": reference.source, "chunk_id": reference.chunk_id}
            for reference in topic.references
        ],
        "fingerprint": topic.fingerprint,
    }


def document_source_to_payload(document: DocumentSource) -> dict[str, object]:
    return {
        "name": document.name,
        "chunk_count": document.chunk_count,
        "fingerprint": document.fingerprint,
    }


def topics_from_payload(
    raw_topics: object, chunks: Sequence[ChunkLike]
) -> tuple[ProjectTopic, ...]:
    if not isinstance(raw_topics, list):
        raise ValueError("project_topics 不是列表")
    valid_references = {
        ChunkReference(chunk.source, chunk.chunk_id): chunk for chunk in chunks
    }
    topics: list[ProjectTopic] = []
    seen_ids: set[str] = set()
    for raw_topic in raw_topics:
        if not isinstance(raw_topic, dict):
            raise ValueError("project_topics 项格式错误")
        try:
            topic_id = raw_topic["topic_id"]
            name = raw_topic["name"]
            display_order = int(raw_topic["display_order"])
            raw_aliases = raw_topic["aliases"]
            raw_sources = raw_topic["sources"]
            raw_references = raw_topic["references"]
            fingerprint = raw_topic["fingerprint"]
        except KeyError as exc:
            raise ValueError(f"project_topics 缺少字段 {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError("project_topics display_order 无效") from exc
        if not all(isinstance(item, str) and item for item in (topic_id, name, fingerprint)):
            raise ValueError("project_topics 文本字段无效")
        if (
            topic_id in seen_ids
            or display_order <= 0
            or not isinstance(raw_aliases, list)
            or not isinstance(raw_sources, list)
        ):
            raise ValueError("project_topics 包含重复 ID 或无效列表")
        if not all(isinstance(item, str) and item for item in raw_aliases + raw_sources):
            raise ValueError("project_topics 别名或来源无效")
        if not isinstance(raw_references, list):
            raise ValueError("project_topics references 不是列表")
        references: list[ChunkReference] = []
        for raw_reference in raw_references:
            if not isinstance(raw_reference, dict):
                raise ValueError("project_topics reference 格式错误")
            try:
                reference = ChunkReference(
                    source=str(raw_reference["source"]),
                    chunk_id=int(raw_reference["chunk_id"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("project_topics reference 字段无效") from exc
            if reference not in valid_references:
                raise ValueError("project_topics 引用了不存在的片段")
            references.append(reference)
        topic = ProjectTopic(
            topic_id=topic_id,
            name=name,
            display_order=display_order,
            aliases=tuple(raw_aliases),
            sources=tuple(raw_sources),
            references=tuple(references),
            fingerprint=fingerprint,
        )
        expected_fingerprint = _topic_fingerprint(
            name=topic.name,
            display_order=topic.display_order,
            aliases=topic.aliases,
            sources=topic.sources,
            references=topic.references,
            chunks_by_reference=valid_references,
        )
        if expected_fingerprint != topic.fingerprint:
            raise ValueError("project_topics 指纹校验失败")
        seen_ids.add(topic_id)
        topics.append(topic)
    display_orders = [topic.display_order for topic in topics]
    if sorted(display_orders) != list(range(1, len(topics) + 1)):
        raise ValueError("project_topics display_order 不连续或重复")
    return tuple(sorted(topics, key=lambda topic: topic.display_order))


def document_sources_from_payload(
    raw_documents: object, chunks: Sequence[ChunkLike]
) -> tuple[DocumentSource, ...]:
    if not isinstance(raw_documents, list):
        raise ValueError("documents 不是列表")
    documents: list[DocumentSource] = []
    for item in raw_documents:
        if not isinstance(item, dict):
            raise ValueError("documents 项格式错误")
        try:
            document = DocumentSource(
                name=str(item["name"]),
                chunk_count=int(item["chunk_count"]),
                fingerprint=str(item["fingerprint"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("documents 字段无效") from exc
        if not document.name or document.chunk_count < 0 or len(document.fingerprint) != 64:
            raise ValueError("documents 字段无效")
        documents.append(document)

    expected = derive_document_sources(chunks, (item.name for item in documents))
    if documents != list(expected):
        raise ValueError("documents 元数据与片段不一致")
    return tuple(documents)
