from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence
from uuid import uuid4

from .project_topics import (
    INDEX_VERSION,
    DocumentSource,
    ProjectTopic,
    ProjectTopicMatch,
    derive_document_sources,
    derive_project_topics,
    document_source_to_payload,
    document_sources_from_payload,
    index_fingerprint as calculate_index_fingerprint,
    match_project_topic as find_project_topic,
    match_project_topics as find_project_topics,
    project_heading_offsets,
    resolve_project_ordinal as find_project_ordinal,
    resolve_project_ordinals as find_project_ordinals,
    topic_to_payload,
    topics_from_payload,
)


@dataclass(frozen=True)
class KnowledgeChunk:
    text: str
    source: str
    chunk_id: int
    parent: str = ""
    section: str = ""
    kind: str = "legacy"


@dataclass(frozen=True)
class SearchResult:
    chunk: KnowledgeChunk
    score: float


@dataclass(frozen=True)
class ProjectQueryFacet:
    """One deterministic aspect extracted from a compound project question."""

    key: str
    label: str
    query: str


@dataclass(frozen=True)
class ProjectFacetSearch:
    """Focused retrieval results for one :class:`ProjectQueryFacet`."""

    facet: ProjectQueryFacet
    results: tuple[SearchResult, ...]


def _tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text without an external segmenter."""
    lowered = text.lower()
    latin = re.findall(r"[a-z0-9_+#.-]{2,}", lowered)
    chinese_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    chinese: list[str] = []
    for run in chinese_runs:
        chinese.extend(run)
        chinese.extend(run[i : i + 2] for i in range(len(run) - 1))
    return latin + chinese


_QUERY_EXPANSIONS = (
    (("背景", "痛点", "目标", "为什么做"), "业务背景 场景 目标 问题"),
    (("负责", "职责", "贡献", "做了什么"), "职责 负责 实现 交付"),
    (("架构", "流程", "模块", "协作", "怎么实现"), "架构 流程 状态 编排 节点 接口"),
    (("模型", "选型", "部署", "显卡", "gpu", "vllm"), "模型 选型 部署 量化 GPU 服务"),
    (("难点", "异常", "失败", "兜底", "幻觉", "可靠"), "难点 异常 失败 降级 恢复 可靠性"),
    (("成果", "效果", "结果", "指标", "提升", "准确率"), "成果 状态 指标 结果 评估 口径"),
)


def _query_tokens(text: str) -> list[str]:
    """Add a small deterministic interview-intent vocabulary to BM25."""

    compact = re.sub(r"\s+", "", text.casefold())
    tokens = _tokenize(text)
    if "agent" in compact and any(marker in compact for marker in ("单", "多", "协作")):
        tokens.extend(_tokenize("单 Agent 多 Agent 协作 编排 规模化"))
    # Long spoken questions already contain enough lexical evidence. Expanding
    # them can let generic model/deployment notes overpower a rare project term
    # such as BOM, OCR, or Windchill.
    if len(compact) > 10:
        return list(dict.fromkeys(tokens))
    for markers, expansion in _QUERY_EXPANSIONS:
        if any(marker in compact for marker in markers):
            tokens.extend(_tokenize(expansion))
    return list(dict.fromkeys(tokens))


def _allow_pending_items(query: str) -> bool:
    return re.search(
        r"待确认|确认|真实|实际|口径|多少|指标|准确率|命中率|auc|qps|f1",
        query,
        re.IGNORECASE,
    ) is not None


def _is_basic_information_query(query: str) -> bool:
    """Route common candidate-profile questions away from project details."""

    compact = re.sub(r"\s+", "", query).lower()
    markers = (
        "自我介绍",
        "介绍一下自己",
        "简单介绍自己",
        "个人介绍",
        "个人背景",
        "候选人定位",
        "工作经历",
        "职业经历",
        "职业主线",
        "职业规划",
        "技术栈",
        "核心技能",
        "擅长什么",
        "你的优势",
        "你的优点",
        "你的缺点",
        "你的不足",
        "为什么录用你",
        "为什么选择我们",
        "为什么来我们",
        "为什么应聘",
        "薪资",
        "期望待遇",
        "到岗时间",
        "什么时候到岗",
        "离职",
        "离开上一家公司",
        "上一家公司出来",
        "空窗期",
        "待业期",
        "ai辅助开发",
        "怎么用ai写代码",
    )
    return any(marker in compact for marker in markers)


# BM25 still scores individual Chinese characters so that terse resume wording
# remains searchable.  Those characters are intentionally excluded from the
# null-retrieval decision: common interview phrasing such as "什么" and "怎么"
# otherwise looks relevant to almost every long answer in the knowledge base.
_QUERY_EVIDENCE_NOISE = frozenset(
    {
        "什么",
        "怎么",
        "如何",
        "为什",
        "什么",
        "么做",
        "你的",
        "你们",
        "我的",
        "我们",
        "请问",
        "说说",
        "介绍",
        "一下",
        "有哪",
        "哪些",
        "是否",
        "有没",
        "没有",
        "这个",
        "那个",
        "项目",
        "技术",
        "方案",
        "使用",
        "用了",
        "实现",
        "做了",
        "负责",
        "架构",
        "原因",
        "问题",
    }
)
_QUERY_EVIDENCE_NOISE_CHARACTERS = frozenset("的了吗呢吧啊呀和与及或你我他它这那是有无请说问")
_QUERY_EVIDENCE_LATIN_NOISE = frozenset(
    {"what", "why", "how", "the", "and", "or", "project"}
)


def _query_evidence_terms(text: str) -> tuple[str, ...]:
    """Return stable lexical anchors from the original, unexpanded query."""

    lowered = text.casefold()
    terms: list[str] = [
        token
        for token in re.findall(r"[a-z0-9_+#.-]{2,}", lowered)
        if token not in _QUERY_EVIDENCE_LATIN_NOISE
    ]
    for run in re.findall(r"[\u4e00-\u9fff]+", lowered):
        for index in range(len(run) - 1):
            token = run[index : index + 2]
            if token in _QUERY_EVIDENCE_NOISE:
                continue
            if any(character in _QUERY_EVIDENCE_NOISE_CHARACTERS for character in token):
                continue
            terms.append(token)
    return tuple(dict.fromkeys(terms))


def _minimum_corpus_evidence(term_count: int) -> int:
    if term_count <= 0:
        return 0
    if term_count <= 2:
        return term_count
    # Adjacent Chinese bigrams inevitably include word-boundary pairs (for
    # example "优化订单" also yields "化订").  Requiring a quarter of a
    # longer query plus at least two anchors is strict enough to reject generic
    # technical questions without penalising natural paraphrases.
    return max(2, math.ceil(term_count * 0.25))


_PROJECT_FACET_SPECS = (
    (
        "background",
        "背景",
        ("背景", "痛点", "目标", "为什么做", "业务场景", "需求来源"),
        "项目背景 业务痛点 目标 场景 为什么做",
    ),
    (
        "responsibility",
        "职责",
        ("职责", "负责", "贡献", "做了什么", "承担", "个人角色", "分工"),
        "个人职责 负责 贡献 实现 交付 分工",
    ),
    (
        "architecture",
        "架构",
        (
            "架构", "技术方案", "解决方案", "解决办法", "怎么解决", "系统设计",
            "流程", "模块", "链路", "怎么实现", "选型", "模型选择", "特征",
        ),
        "技术架构 解决方案 系统设计 流程 模块 链路 接口 实现 选型 特征",
    ),
    (
        "challenges",
        "难点",
        ("难点", "挑战", "异常", "失败", "兜底", "可靠性", "风险", "踩坑", "故障"),
        "项目难点 挑战 异常 失败 降级 兜底 恢复 可靠性",
    ),
    (
        "results",
        "结果",
        ("结果", "成果", "效果", "价值", "收益", "落地", "交付状态"),
        "项目结果 成果 效果 价值 收益 落地 交付状态",
    ),
    (
        "metrics",
        "指标",
        ("指标", "准确率", "命中率", "提升了多少", "降低了多少", "qps", "auc", "f1", "延迟", "吞吐"),
        "评估指标 准确率 命中率 提升 降低 QPS AUC F1 延迟 吞吐 口径",
    ),
    (
        "deployment",
        "部署",
        ("部署", "上线", "生产环境", "显卡", "gpu", "vllm", "docker", "资源", "成本"),
        "部署 上线 生产环境 服务 GPU vLLM Docker 资源 成本 容错",
    ),
)

_PROJECT_FACET_SECTION_MARKERS = {
    "background": ("背景", "目标", "场景", "需求"),
    "responsibility": ("职责", "贡献", "负责", "分工", "角色"),
    "architecture": ("架构", "流程", "链路", "编排", "模块", "方案"),
    "challenges": ("难点", "挑战", "可靠", "异常", "兜底", "风险", "故障"),
    "results": ("成果", "结果", "效果", "价值", "收益", "状态", "交付"),
    "metrics": ("指标", "评估", "口径", "准确", "命中", "成果"),
    "deployment": ("部署", "上线", "生产", "资源", "gpu", "服务"),
}


def split_project_query_facets(text: str) -> tuple[ProjectQueryFacet, ...]:
    """Deterministically split a project question into searchable aspects.

    The returned query strings deliberately contain focused vocabulary rather
    than the full compound utterance, preventing one verbose clause from
    dominating every facet.  With no explicit facet, an ``overview`` item keeps
    the original question so callers can use this as a general entry point.
    """

    compact = re.sub(r"\s+", "", text.casefold())
    if not compact:
        return ()
    facets = tuple(
        ProjectQueryFacet(key=key, label=label, query=query)
        for key, label, markers, query in _PROJECT_FACET_SPECS
        if any(marker in compact for marker in markers)
    )
    if facets:
        return facets
    return (ProjectQueryFacet(key="overview", label="概览", query=text.strip()),)


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    if chunk_size <= overlap or overlap < 0:
        raise ValueError("chunk_size 必须大于 overlap，且 overlap 不能为负数")
    normalized = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        hard_end = min(start + chunk_size, len(normalized))
        end = hard_end
        if hard_end < len(normalized):
            boundary_floor = start + int(chunk_size * 0.65)
            candidates = [normalized.rfind(mark, boundary_floor, hard_end) for mark in ("\n\n", "。", "！", "？", ";", "；")]
            best = max(candidates)
            if best >= boundary_floor:
                end = best + 1
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


_INTERVIEW_SCHEMA_RE = re.compile(
    r"(?m)^schema\s*:\s*interview-kb/v1\s*$", re.IGNORECASE
)
_PARENT_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_CHILD_HEADING_RE = re.compile(r"^###\s+(.+?)\s*$")
_PROJECT_PARENT_RE = re.compile(r"^项目\s+\d{2}\s*[：:]\s*(.+?)\s*$")


def _clean_markdown_block(lines: list[str]) -> str:
    return "\n".join(lines).strip()


def _split_large_child(body: str, max_size: int = 1200) -> list[str]:
    """Split an oversized child only at level-four semantic boundaries."""

    if len(body) <= max_size:
        return [body] if body else []

    lines = body.splitlines()
    units: list[str] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("#### ") and current:
            units.append(_clean_markdown_block(current))
            current = []
        current.append(line)
    if current:
        units.append(_clean_markdown_block(current))

    if len(units) == 1:
        return split_text(body, chunk_size=max_size, overlap=0)

    chunks: list[str] = []
    pending = ""
    for unit in units:
        if len(unit) > max_size:
            if pending:
                chunks.append(pending)
                pending = ""
            chunks.extend(split_text(unit, chunk_size=max_size, overlap=0))
            continue
        combined = f"{pending}\n\n{unit}".strip() if pending else unit
        if len(combined) <= max_size:
            pending = combined
        else:
            chunks.append(pending)
            pending = unit
    if pending:
        chunks.append(pending)
    return chunks


def _canonical_interview_chunks(source: str, text: str) -> list[KnowledgeChunk]:
    """Create parent-child chunks from the canonical interview knowledge schema."""

    if _INTERVIEW_SCHEMA_RE.search(text) is None:
        return []

    chunks: list[KnowledgeChunk] = []
    parent = ""
    child = ""
    parent_preamble: list[str] = []
    child_lines: list[str] = []

    def flush_child() -> None:
        nonlocal child_lines
        body = _clean_markdown_block(child_lines)
        child_lines = []
        if not parent or not body:
            return

        section = child or "概览"
        project_match = _PROJECT_PARENT_RE.match(parent)
        if project_match:
            kind = "project_summary" if section == "摘要" else "project_child"
            metadata = _clean_markdown_block(
                [
                    line
                    for line in parent_preamble
                    if re.match(r"^\s*>\s*(?:别名|来源)\s*[：:]", line)
                ]
            )
        elif parent == "基本信息":
            kind = "basic_child"
            metadata = ""
        elif parent == "补充问答":
            kind = "supplement_child"
            metadata = ""
        else:
            kind = "document_child"
            metadata = ""

        for part in _split_large_child(body):
            prefix = f"## {parent}\n检索主题：{section}"
            chunk_text = "\n\n".join(
                item for item in (prefix, metadata, part) if item
            )
            chunks.append(
                KnowledgeChunk(
                    text=chunk_text,
                    source=source,
                    chunk_id=len(chunks),
                    parent=parent,
                    section=section,
                    kind=kind,
                )
            )

    for raw_line in text.replace("\r\n", "\n").splitlines():
        parent_match = _PARENT_HEADING_RE.match(raw_line)
        if parent_match:
            flush_child()
            parent = parent_match.group(1).strip()
            child = ""
            parent_preamble = []
            continue

        child_match = _CHILD_HEADING_RE.match(raw_line)
        if child_match and parent:
            flush_child()
            child = child_match.group(1).strip()
            continue

        if not parent:
            continue
        if child:
            child_lines.append(raw_line)
        else:
            parent_preamble.append(raw_line)

    flush_child()
    return chunks


def _split_index_document(source: str, text: str) -> list[KnowledgeChunk]:
    """Use schema-aware parent-child chunks, with a legacy text fallback."""

    canonical = _canonical_interview_chunks(source, text)
    if canonical:
        return canonical

    offsets = project_heading_offsets(text, source)
    if not offsets:
        pieces = split_text(text)
    else:
        boundaries = tuple(dict.fromkeys((0, *offsets, len(text))))
        pieces: list[str] = []
        for start, end in zip(boundaries, boundaries[1:]):
            if end <= start:
                continue
            pieces.extend(split_text(text[start:end]))
    return [
        KnowledgeChunk(text=piece, source=source, chunk_id=index)
        for index, piece in enumerate(pieces)
    ]


class KnowledgeBase:
    """Small persistent BM25 knowledge base optimized for local resumes."""

    def __init__(self, index_path: str | Path = "data/knowledge_index.json") -> None:
        self.index_path = Path(index_path)
        self._lock = threading.RLock()
        self.load_error = ""
        self.chunks: list[KnowledgeChunk] = []
        self._project_topics: tuple[ProjectTopic, ...] = ()
        self._document_sources: tuple[DocumentSource, ...] = ()
        self._index_version = INDEX_VERSION
        self._index_fingerprint = calculate_index_fingerprint([])
        self._tokens: list[list[str]] = []
        self._doc_freq: Counter[str] = Counter()
        self._avg_len = 0.0
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.index_path.exists():
                self._rebuild_stats([])
                self._reset_metadata([])
                self.load_error = ""
                return
            try:
                payload = json.loads(self.index_path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise TypeError("索引根节点不是对象")
                chunks = [KnowledgeChunk(**item) for item in payload.get("chunks", [])]
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                # A forced shutdown during an older non-atomic write must not
                # prevent the assistant from starting before an interview.
                self._rebuild_stats([])
                self._reset_metadata([])
                self.load_error = f"知识库索引读取失败，已临时使用空知识库：{exc}"
                return
            self._rebuild_stats(chunks)
            self._load_metadata(payload, chunks)

    def replace_documents(self, documents: Iterable[tuple[str, str]]) -> int:
        document_items = [(str(source), text) for source, text in documents]
        chunks: list[KnowledgeChunk] = []
        for source, text in document_items:
            chunks.extend(_split_index_document(source, text))
        project_topics = derive_project_topics(chunks)
        document_sources = derive_document_sources(
            chunks, (source for source, _ in document_items)
        )
        fingerprint = calculate_index_fingerprint(chunks)
        payload = json.dumps(
            {
                "version": INDEX_VERSION,
                "fingerprint": fingerprint,
                "documents": [
                    document_source_to_payload(document) for document in document_sources
                ],
                "project_topics": [topic_to_payload(topic) for topic in project_topics],
                "chunks": [asdict(chunk) for chunk in chunks],
            },
            ensure_ascii=False,
            indent=2,
        )
        temporary_path = self.index_path.with_name(
            f"{self.index_path.name}.{uuid4().hex}.tmp"
        )
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Tokenisation and disk output happen before the brief commit lock;
            # an active search can keep using the previous complete index.
            temporary_path.write_text(payload, encoding="utf-8")
            with self._lock:
                temporary_path.replace(self.index_path)
                self._rebuild_stats(chunks)
                self._project_topics = project_topics
                self._document_sources = document_sources
                self._index_version = INDEX_VERSION
                self._index_fingerprint = fingerprint
                self.load_error = ""
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        query_tokens = _query_tokens(query)
        with self._lock:
            if not query_tokens or not self.chunks:
                return []
            structured = any(chunk.kind != "legacy" for chunk in self.chunks)
            if structured and _is_basic_information_query(query):
                basic_indices = [
                    index
                    for index, chunk in enumerate(self.chunks)
                    if chunk.kind == "basic_child"
                ]
                basic_results = self._search_indices(
                    query_tokens, basic_indices, top_k
                )
                if not basic_results:
                    return []
                # Candidate-profile questions are narrow. Do not pad the model
                # context with weakly related profile sections merely to fill
                # ``top_k``; a quarter of the best score keeps genuinely useful
                # career context while removing lexical noise.
                score_floor = basic_results[0].score * 0.25
                return [
                    result
                    for result in basic_results
                    if result.score >= score_floor
                ]
            focused_indices = [
                index
                for index, chunk in enumerate(self.chunks)
                if chunk.kind != "project_summary"
                and (_allow_pending_items(query) or chunk.section != "待确认事项")
            ]
            # Score every small local chunk, then apply evidence coverage before
            # slicing.  This prevents common Chinese question words from
            # occupying all top-k positions ahead of the one chunk that
            # actually contains an identifier such as BM25 or Windchill.
            candidates = self._search_indices(
                query_tokens,
                focused_indices,
                len(focused_indices),
            )
            results = self._gate_global_results(
                query,
                candidates,
                focused_indices,
                top_k,
            )
            if not structured:
                return results
            return self._add_parent_summaries(results, top_k)

    @property
    def project_topics(self) -> tuple[ProjectTopic, ...]:
        with self._lock:
            return self._project_topics

    @property
    def document_sources(self) -> tuple[DocumentSource, ...]:
        with self._lock:
            return self._document_sources

    @property
    def index_version(self) -> int:
        with self._lock:
            return self._index_version

    @property
    def index_fingerprint(self) -> str:
        with self._lock:
            return self._index_fingerprint

    def match_project_topic(self, text: str) -> ProjectTopicMatch | None:
        with self._lock:
            return find_project_topic(text, self._project_topics)

    def match_project_topics(
        self,
        text: str,
        *,
        active_topic_id: str = "",
    ) -> tuple[ProjectTopicMatch, ...]:
        """Return every explicit named or ordinal project in a question."""

        with self._lock:
            return find_project_topics(
                text,
                self._project_topics,
                active_topic_id=active_topic_id,
            )

    def resolve_project_ordinal(
        self,
        text: str,
        *,
        active_topic_id: str = "",
    ) -> ProjectTopicMatch | None:
        """Resolve resume-order references such as “第二个项目”."""

        with self._lock:
            return find_project_ordinal(
                text,
                self._project_topics,
                active_topic_id=active_topic_id,
            )

    def resolve_project_ordinals(
        self,
        text: str,
        *,
        active_topic_id: str = "",
    ) -> tuple[ProjectTopicMatch, ...]:
        """Resolve all explicit resume-order references in a comparison."""

        with self._lock:
            return find_project_ordinals(
                text,
                self._project_topics,
                active_topic_id=active_topic_id,
            )

    def topic_references(self, topic: ProjectTopic | str) -> list[KnowledgeChunk]:
        """Return all indexed chunks assigned to a topic in document order."""

        with self._lock:
            resolved = self._resolve_topic(topic)
            if resolved is None:
                return []
            wanted = {
                (reference.source, reference.chunk_id)
                for reference in resolved.references
            }
            return [
                chunk
                for chunk in self.chunks
                if (chunk.source, chunk.chunk_id) in wanted
            ]

    def search_topic(
        self, topic: ProjectTopic | str, query: str, top_k: int = 4
    ) -> list[SearchResult]:
        """Return parent context, focused project children, and useful guidance."""

        query_tokens = _query_tokens(query)
        with self._lock:
            resolved = self._resolve_topic(topic)
            if resolved is None or not query_tokens or top_k <= 0:
                return []
            wanted = {
                (reference.source, reference.chunk_id)
                for reference in resolved.references
            }
            indices = [
                index
                for index, chunk in enumerate(self.chunks)
                if (chunk.source, chunk.chunk_id) in wanted
            ]
            if not any(self.chunks[index].kind.startswith("project_") for index in indices):
                return self._search_indices(query_tokens, indices, top_k)

            summary_indices = [
                index
                for index in indices
                if self.chunks[index].kind == "project_summary"
            ]
            child_indices = [
                index
                for index in indices
                if self.chunks[index].kind == "project_child"
            ]
            children = self._search_indices(
                query_tokens, child_indices, max(top_k, 3)
            )

            if top_k == 1:
                if children:
                    return children[:1]
                return self._search_indices(query_tokens, summary_indices, 1)

            results: list[SearchResult] = []
            if summary_indices:
                summary = self.chunks[summary_indices[0]]
                leading_score = max((item.score for item in children), default=0.0) + 0.001
                results.append(SearchResult(summary, leading_score))

            child_limit = min(2, max(0, top_k - len(results)))
            results.extend(children[:child_limit])
            remaining = top_k - len(results)

            if remaining > 0:
                supplement_indices = [
                    index
                    for index, chunk in enumerate(self.chunks)
                    if chunk.kind == "supplement_child"
                    and (
                        _allow_pending_items(query)
                        or chunk.section != "待确认事项"
                    )
                ]
                supplement = self._search_indices(query_tokens, supplement_indices, 1)
                if supplement:
                    results.extend(supplement)
                    remaining -= 1

            if remaining > 0:
                results.extend(children[child_limit : child_limit + remaining])
            return results[:top_k]

    def search_topic_facets(
        self,
        topic: ProjectTopic | str,
        query: str,
        *,
        top_k_per_facet: int = 1,
    ) -> tuple[ProjectFacetSearch, ...]:
        """Retrieve each explicit aspect of a compound project question."""

        if top_k_per_facet <= 0:
            return ()
        facets = split_project_query_facets(query)
        reference_count = max(8, len(self.topic_references(topic)) + 1)
        groups: list[ProjectFacetSearch] = []
        for facet in facets:
            candidates = [
                result
                for result in self.search_topic(
                    topic,
                    facet.query,
                    top_k=reference_count,
                )
                if result.chunk.kind.startswith("project_")
            ]
            section_markers = _PROJECT_FACET_SECTION_MARKERS.get(facet.key, ())
            section_matches = [
                result
                for result in candidates
                if any(
                    marker in result.chunk.section.casefold()
                    for marker in section_markers
                )
            ]
            # Curated canonical section titles are stronger routing evidence
            # than generic words repeated in every project body. Fall back to
            # lexical ranking for legacy or unusually titled material.
            selected = section_matches or candidates
            selected.sort(
                key=lambda result: (
                    sum(
                        marker in result.chunk.section.casefold()
                        for marker in section_markers
                    ),
                    result.score,
                ),
                reverse=True,
            )
            groups.append(
                ProjectFacetSearch(
                    facet=facet,
                    results=tuple(selected[:top_k_per_facet]),
                )
            )
        return tuple(groups)

    def clear(self) -> None:
        with self._lock:
            if self.index_path.exists():
                self.index_path.unlink()
            self._rebuild_stats([])
            self._reset_metadata([])
            self.load_error = ""

    def _resolve_topic(self, topic: ProjectTopic | str) -> ProjectTopic | None:
        topic_id = topic.topic_id if isinstance(topic, ProjectTopic) else str(topic)
        for candidate in self._project_topics:
            if candidate.topic_id == topic_id:
                return candidate
        match = find_project_topic(topic_id, self._project_topics)
        return match.topic if match is not None else None

    def _add_parent_summaries(
        self, results: list[SearchResult], top_k: int
    ) -> list[SearchResult]:
        """Attach one project summary when a generic search hits its child."""

        if top_k <= 0:
            return []
        summaries = {
            chunk.parent: chunk
            for chunk in self.chunks
            if chunk.kind == "project_summary" and chunk.parent
        }
        output: list[SearchResult] = []
        included = set()
        summarized_parents: set[str] = set()
        for result in results:
            key = (result.chunk.source, result.chunk.chunk_id)
            if key not in included:
                output.append(result)
                included.add(key)
            if len(output) >= top_k:
                break
            chunk = result.chunk
            if chunk.kind != "project_child" or chunk.parent in summarized_parents:
                continue
            summary = summaries.get(chunk.parent)
            if summary is None:
                continue
            summary_key = (summary.source, summary.chunk_id)
            if summary_key not in included:
                output.append(SearchResult(summary, max(0.0, result.score - 0.001)))
                included.add(summary_key)
            summarized_parents.add(chunk.parent)
            if len(output) >= top_k:
                break
        return output[:top_k]

    def _gate_global_results(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        indices: Sequence[int],
        top_k: int,
    ) -> list[SearchResult]:
        """Reject global BM25 hits unsupported by meaningful query anchors."""

        if top_k <= 0 or not candidates:
            return []
        evidence_terms = set(_query_evidence_terms(query))
        if not evidence_terms:
            return []

        available_terms: set[str] = set()
        for index in indices:
            available_terms.update(evidence_terms.intersection(self._tokens[index]))

        latin_terms = {
            term
            for term in evidence_terms
            if re.fullmatch(r"[a-z0-9_+#.-]{2,}", term) is not None
        }
        # Technical identifiers carry much more intent than surrounding spoken
        # filler.  If the KB has Python but never mentions GIL, returning a
        # Python resume paragraph for "Python GIL" is still a false positive.
        if latin_terms - available_terms:
            return []
        if len(available_terms) < _minimum_corpus_evidence(len(evidence_terms)):
            return []

        index_by_reference = {
            (self.chunks[index].source, self.chunks[index].chunk_id): index
            for index in indices
        }
        ranked: list[tuple[float, int, float, SearchResult]] = []
        minimum_result_evidence = max(1, math.ceil(len(evidence_terms) * 0.18))
        for result in candidates:
            index = index_by_reference.get(
                (result.chunk.source, result.chunk.chunk_id)
            )
            if index is None:
                continue
            matched = evidence_terms.intersection(self._tokens[index])
            if len(matched) < minimum_result_evidence:
                continue
            if latin_terms and not latin_terms.intersection(matched):
                continue
            coverage = len(matched) / len(evidence_terms)
            ranked.append((coverage, len(matched), result.score, result))

        ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in ranked[:top_k]]

    def _search_indices(
        self, query_tokens: list[str], indices: Iterable[int], top_k: int
    ) -> list[SearchResult]:
        selected = list(indices)
        if not selected or top_k <= 0:
            return []
        n_docs = len(selected)
        local_doc_freq: Counter[str] = Counter()
        for index in selected:
            local_doc_freq.update(set(self._tokens[index]))
        local_avg_len = sum(len(self._tokens[index]) for index in selected) / n_docs
        k1, b = 1.5, 0.75
        scores: list[tuple[float, int]] = []
        for doc_index in selected:
            tokens = self._tokens[doc_index]
            counts = Counter(tokens)
            doc_len = max(len(tokens), 1)
            score = 0.0
            for token in set(query_tokens):
                frequency = counts[token]
                if not frequency:
                    continue
                df = local_doc_freq[token]
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (
                    1 - b + b * doc_len / max(local_avg_len, 1)
                )
                score += idf * frequency * (k1 + 1) / denominator
            # Level-three headings are curated retrieval intents in the
            # canonical KB. A modest heading match prevents a short generic
            # paragraph from outranking the purpose-built child section.
            section_tokens = set(_tokenize(self.chunks[doc_index].section))
            score += 1.25 * len(set(query_tokens) & section_tokens)
            if score > 0:
                scores.append((score, doc_index))
        scores.sort(reverse=True)
        return [SearchResult(self.chunks[index], score) for score, index in scores[:top_k]]

    def _reset_metadata(self, chunks: list[KnowledgeChunk]) -> None:
        self._project_topics = derive_project_topics(chunks)
        self._document_sources = derive_document_sources(chunks)
        self._index_version = INDEX_VERSION
        self._index_fingerprint = calculate_index_fingerprint(chunks)

    def _load_metadata(
        self, payload: dict[str, object], chunks: list[KnowledgeChunk]
    ) -> None:
        warnings: list[str] = []
        raw_version = payload.get("version", 1)
        try:
            version = int(raw_version)
        except (TypeError, ValueError):
            version = 1
            warnings.append("索引版本无效")

        fingerprint = calculate_index_fingerprint(chunks)
        if version >= INDEX_VERSION:
            try:
                project_topics = topics_from_payload(payload.get("project_topics"), chunks)
            except (TypeError, ValueError) as exc:
                project_topics = derive_project_topics(chunks)
                warnings.append(f"项目话题元数据已重建：{exc}")
            try:
                document_sources = document_sources_from_payload(
                    payload.get("documents"), chunks
                )
            except (TypeError, ValueError) as exc:
                document_sources = derive_document_sources(chunks)
                warnings.append(f"文件元数据已重建：{exc}")
            stored_fingerprint = payload.get("fingerprint")
            if stored_fingerprint != fingerprint:
                warnings.append("索引指纹已重新计算")
        else:
            # v1 only stored chunks.  Derive all new metadata in memory without
            # rewriting the user's file during application startup.
            project_topics = derive_project_topics(chunks)
            document_sources = derive_document_sources(chunks)

        self._project_topics = project_topics
        self._document_sources = document_sources
        self._index_version = version
        self._index_fingerprint = fingerprint
        self.load_error = (
            "知识库元数据异常，已安全重建：" + "；".join(warnings)
            if warnings
            else ""
        )

    def _rebuild_stats(self, chunks: list[KnowledgeChunk]) -> None:
        self.chunks = chunks
        self._tokens = [_tokenize(chunk.text) for chunk in chunks]
        self._doc_freq = Counter()
        for tokens in self._tokens:
            self._doc_freq.update(set(tokens))
        self._avg_len = (
            sum(len(tokens) for tokens in self._tokens) / len(self._tokens)
            if self._tokens
            else 0.0
        )


def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        for encoding in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                return content.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"无法识别 {filename} 的文本编码")
    if suffix == ".pdf":
        from io import BytesIO

        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        from io import BytesIO

        from docx import Document

        document = Document(BytesIO(content))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            paragraphs.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        return "\n".join(paragraphs)
    raise ValueError(f"暂不支持 {suffix or '无扩展名'} 文件，请使用 PDF、DOCX、TXT 或 MD")
