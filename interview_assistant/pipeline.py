from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Literal

from .config import AnswerStyle, DeepSeekConfig
from .deepseek import DeepSeekClient, should_use_resume
from .knowledge import KnowledgeBase, SearchResult
from .project_topics import has_project_ordinal_reference


@dataclass(frozen=True)
class InterviewTurn:
    question: str
    answer: str
    turn_id: str = ""
    revision: int = 1


@dataclass
class _ProjectMemory:
    """Conversation memory for one normalized resume project.

    ``topic_id`` comes from the knowledge index, so aliases found in a resume
    and a project manuscript converge on this same object.  A transient memory
    is used as a compatibility fallback when an old/unstructured index cannot
    confidently resolve a project name.
    """

    topic_id: str
    name: str
    indexed: bool
    anchor_question: str = ""
    anchor_turn: InterviewTurn | None = None
    turns: list[InterviewTurn] = field(default_factory=list)
    references: list[SearchResult] = field(default_factory=list)


_PROJECT_ANCHOR_FILLERS = (
    "介绍一下", "做了什么", "主要做什么", "主要负责什么", "负责的", "参与的",
    "做过的", "说说", "讲讲", "聊聊", "谈谈", "请", "一下", "这个", "那个",
    "该", "关于", "项目", "系统", "平台", "产品", "业务", "经历", "开发", "设计",
    "搭建", "落地", "实现", "是什么", "怎么", "如何", "为什么", "你", "我", "的",
)


def _project_anchor_terms(question: str) -> tuple[str, ...]:
    """Extract only the distinctive words from an explicit project question.

    The terms are used solely to choose one already-retrieved chunk to pin to
    the active topic. This is intentionally lexical and local: it adds no model
    request and therefore no perceptible latency to live answering.
    """
    compact = re.sub(r"\s+", "", question.lower())
    for filler in sorted(_PROJECT_ANCHOR_FILLERS, key=len, reverse=True):
        compact = compact.replace(filler, "")
    compact = re.sub(r"[^a-z0-9_+#.\-\u4e00-\u9fff]+", " ", compact)

    terms: list[str] = []
    for latin in re.findall(r"[a-z0-9_+#.\-]{2,}", compact):
        terms.append(latin)
    for chinese in re.findall(r"[\u4e00-\u9fff]{2,}", compact):
        terms.append(chinese)
        if len(chinese) > 2:
            terms.extend(chinese[index : index + 2] for index in range(len(chinese) - 1))
    return tuple(dict.fromkeys(terms))


def _pick_topic_reference(
    question: str,
    references: list[SearchResult],
) -> list[SearchResult]:
    """Keep one reference that most clearly names the active project."""
    if not references:
        return []
    terms = _project_anchor_terms(question)
    if not terms:
        return [references[0]]

    def topic_score(reference: SearchResult) -> tuple[int, float]:
        text = reference.chunk.text.lower()
        lexical_score = sum((len(term) ** 2) * text.count(term) for term in terms)
        heading_score = 0
        for line in text.splitlines():
            if not any(term in line for term in terms):
                continue
            compact_line = line.lstrip()
            if compact_line.startswith("#") or re.search(r"项目[一二三四五六七八九十\d]+[.、．]", line):
                heading_score = 10_000
                break
        return heading_score + lexical_score, reference.score

    return [max(references, key=topic_score)]


def _merge_topic_references(
    pinned: list[SearchResult],
    current: list[SearchResult],
    limit: int = 3,
) -> list[SearchResult]:
    """Put active-project evidence first while retaining question-specific hits."""
    merged: list[SearchResult] = []
    seen: set[tuple[str, int]] = set()
    for reference in [*pinned, *current]:
        key = (reference.chunk.source, reference.chunk.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        merged.append(reference)
        if len(merged) >= limit:
            break
    return merged


ContextLink = Literal["independent", "immediate", "project"]


_CONTEXT_SWITCH_MARKERS = (
    "换个问题", "下一个问题", "另外一个问题", "接下来问", "再问一个",
)

_PROJECT_DEICTIC_MARKERS = (
    "这个项目", "那个项目", "该项目", "上述项目", "前面的项目", "刚才的项目",
    "这个系统", "那个系统", "该系统", "上述系统",
    "这个平台", "该平台", "这个产品", "该产品", "这个业务", "该业务",
)

_REFERENCE_MARKERS = (
    "这个", "上述", "刚才", "前面", "你说的", "你提到的", "其中",
    "刚提到", "刚说到", "前面提到",
    "它的", "那为什么", "为什么这样", "为什么这么", "然后呢", "还有呢",
    "这样做", "这么做", "这种做法", "这种方式", "这个方案", "这个方法",
    "时间复杂度", "空间复杂度", "那有什么", "具体原因", "具体为什么",
)

_PROJECT_FOLLOWUP_ASPECTS = (
    "项目技术架构", "项目架构", "整体架构", "系统架构", "技术选型", "怎么选的",
    "具体怎么做", "具体怎么实现", "怎么实现的", "遇到什么问题", "有什么难点",
    "最大难点", "怎么解决的", "最终效果", "效果如何", "结果怎么样", "指标怎么样",
    "性能怎么样", "如何部署", "怎么优化", "你的贡献", "负责哪部分", "团队规模",
    "效果呢", "结果呢", "上线了吗", "落地了吗", "实际落地", "成本呢", "成本多少",
    "怎么量化", "如何量化", "并发问题", "线上表现", "投入产出", "数据呢",
)

_PROJECT_SCOPE_CUES = (
    "项目", "系统", "平台", "产品", "业务", "技术", "架构", "选型", "职责",
    "负责", "参与", "开发", "设计", "实现", "落地", "部署", "优化", "难点",
    "挑战", "指标", "效果", "成果", "团队", "流程", "方案", "数据", "agent",
)


def _compact_question(question: str) -> str:
    return re.sub(r"\s+", "", question.lower()).strip("，。！？?：:；;、")


def _has_named_subject_before_reason(compact: str) -> bool:
    """Return whether a why-question already states a concrete subject.

    ``Redis 为什么这么快`` is self-contained, while ``你为什么不用 set``
    still omits the operation being challenged and must inherit the prior turn.
    """
    match = re.search(r"为什么|为何|为啥", compact)
    if match is None or match.start() == 0:
        return False
    prefix = compact[: match.start()].strip("，,：:")
    discourse_prefixes = ("这个", "这种", "该", "它", "上述", "前面", "刚才", "你说的", "你提到的")
    return (
        prefix not in {"你", "那", "那么", "所以", "然后", "那你", "那么你"}
        and not prefix.startswith(discourse_prefixes)
    )


def _is_immediate_technical_followup(compact: str) -> bool:
    """Detect an elliptical challenge to the immediately preceding solution."""
    if _has_named_subject_before_reason(compact):
        return False
    patterns = (
        r"(?:那|那么|所以)?(?:你)?(?:为什么|为何|为啥)(?:不|没)(?:直接)?(?:用|使用|采用|选择|通过|改用)",
        r"(?:那|那么|所以)?(?:你)?(?:为什么|为何|为啥)(?:要|会|需要)(?:用|使用|采用|选择|通过)",
        r"(?:能不能|是否可以|可不可以|为什么不能)(?:直接)?(?:用|使用|采用|改成|换成|通过)",
        r"^(?:不用|不使用|不采用|不通过).+(?:吗|呢|可以吗|行不行)$",
        r"^(?:换成|改成|用).+(?:呢|可以吗|行不行)$",
        r"^(?:那|那么)?为什么$",
    )
    return any(re.search(pattern, compact) for pattern in patterns)


def is_contextual_followup(question: str, has_context: bool = True) -> bool:
    """Detect an elliptical follow-up whose missing subject is in prior turns."""
    if not has_context:
        return False
    compact = _compact_question(question)
    if not compact:
        return False
    if any(marker in compact for marker in _CONTEXT_SWITCH_MARKERS):
        return False
    # A concrete project pronoun remains tied to durable project memory even
    # when the sentence itself has a grammatical subject ("这个项目").
    if any(marker in compact for marker in _PROJECT_DEICTIC_MARKERS):
        return True
    if _is_immediate_technical_followup(compact):
        return True
    if _has_named_subject_before_reason(compact):
        return False
    if any(marker in compact for marker in _REFERENCE_MARKERS):
        return True

    # These are common elliptical follow-ups in project interviews. Keep the
    # length bound so a complete, independently stated architecture question
    # does not accidentally inherit an unrelated project.
    return len(compact) <= 24 and any(marker in compact for marker in _PROJECT_FOLLOWUP_ASPECTS)


def classify_context_link(
    question: str,
    *,
    has_context: bool,
    has_active_project: bool,
    last_turn_is_project: bool,
) -> ContextLink:
    """Choose one context lane without another model request.

    Immediate technical challenges inherit only the preceding Q/A. Explicit
    project references use the durable project memory. Complete questions start
    clean, even when an older project is still remembered.
    """
    if not is_contextual_followup(question, has_context=has_context):
        return "independent"

    compact = _compact_question(question)
    explicitly_project_bound = any(marker in compact for marker in _PROJECT_DEICTIC_MARKERS)
    explicitly_project_bound = explicitly_project_bound or any(
        marker in compact
        for marker in ("项目技术架构", "项目架构", "系统架构", "团队规模", "负责哪部分")
    )
    if has_active_project and (explicitly_project_bound or last_turn_is_project):
        return "project"
    return "immediate"


def is_project_topic_anchor(question: str) -> bool:
    """Identify an explicitly introduced project without treating all HR questions as anchors."""
    compact = re.sub(r"\s+", "", question.lower())
    project_markers = ("项目", "系统", "平台", "产品", "业务")
    experience_markers = (
        "介绍", "说说", "讲讲", "做过", "做了", "做的", "负责", "参与",
        "开发", "设计", "搭建", "落地", "实现", "经历",
    )
    return (
        any(marker in compact for marker in project_markers)
        and any(marker in compact for marker in experience_markers)
    )


class InterviewPipeline:
    def __init__(
        self,
        deepseek_config: DeepSeekConfig,
        style: AnswerStyle,
        knowledge_base: KnowledgeBase,
    ) -> None:
        self.client = DeepSeekClient(deepseek_config)
        self.style = style
        self.knowledge_base = knowledge_base
        self._turns: list[InterviewTurn] = []
        self._project_memories: dict[str, _ProjectMemory] = {}
        self._active_project_key: str | None = None
        self._transient_sequence = 0
        self._adjacent_turns: list[InterviewTurn] = []
        self._knowledge_identity = self._read_knowledge_identity()
        # A pipeline owns conversational memory and one HTTP client.  Serialise
        # the rare manual/background overlap so turns cannot be appended out of
        # order and close() cannot invalidate a request mid-stream.
        self._answer_lock = threading.RLock()

    @property
    def turns(self) -> tuple[InterviewTurn, ...]:
        with self._answer_lock:
            return tuple(self._turns)

    @property
    def active_project_topic_id(self) -> str:
        """Return the normalized index topic id, or ``""`` for a fallback topic."""
        with self._answer_lock:
            memory = self._active_project_memory()
            return memory.topic_id if memory is not None and memory.indexed else ""

    @property
    def active_project_topic_name(self) -> str:
        """Return the current normalized project name for unobtrusive UI hints."""
        with self._answer_lock:
            memory = self._active_project_memory()
            return memory.name if memory is not None and memory.indexed else ""

    def reset_conversation(self) -> None:
        """Start a clean interview without rebuilding the local knowledge index."""
        with self._answer_lock:
            self._clear_conversation_memory()
            self._knowledge_identity = self._read_knowledge_identity()

    def close(self) -> None:
        with self._answer_lock:
            self.client.close()

    def answer(
        self,
        question: str,
        on_delta=None,
        *,
        turn_id: str = "",
        revision: int = 1,
    ) -> tuple[str, list[str]]:
        with self._answer_lock:
            return self._answer_locked(
                question,
                on_delta=on_delta,
                turn_id=turn_id,
                revision=max(1, int(revision)),
            )

    def _read_knowledge_identity(self) -> tuple[str, str] | None:
        """Read the cheap, immutable identity exposed by a v2 knowledge index.

        Duck typing keeps custom/test knowledge providers compatible.  No file
        hashing or model request is performed in the answering hot path.
        """
        fingerprint = getattr(self.knowledge_base, "index_fingerprint", None)
        version = getattr(self.knowledge_base, "index_version", None)
        if callable(fingerprint):
            fingerprint = fingerprint()
        if callable(version):
            version = version()
        if fingerprint is None:
            return None
        return str(version or ""), str(fingerprint)

    def _sync_knowledge_identity(self) -> None:
        current = self._read_knowledge_identity()
        if current is None:
            return
        if self._knowledge_identity is not None and current != self._knowledge_identity:
            # A project id is meaningful only inside the index revision that
            # created it.  Never let a previous resume leak into a replacement.
            self._clear_conversation_memory()
        self._knowledge_identity = current

    def _clear_conversation_memory(self) -> None:
        self._turns = []
        self._project_memories = {}
        self._active_project_key = None
        self._transient_sequence = 0
        self._adjacent_turns = []

    def _active_project_memory(self) -> _ProjectMemory | None:
        if self._active_project_key is None:
            return None
        return self._project_memories.get(self._active_project_key)

    def _match_indexed_project(self, question: str) -> Any | None:
        matcher = getattr(self.knowledge_base, "match_project_topic", None)
        if not callable(matcher):
            return None
        match = matcher(question)
        topic = getattr(match, "topic", None) if match is not None else None
        topic_id = str(getattr(topic, "topic_id", "")).strip() if topic is not None else ""
        if not topic_id:
            return None

        # The index may expose a short alias such as “玛氏” for “玛氏项目”.
        # A bare company/brand question must not silently become a project
        # question.  Long explicit names are safe; short aliases additionally
        # need a project-shaped cue in the interviewer wording.
        compact = _compact_question(question)
        alias = _compact_question(str(getattr(match, "matched_alias", "")))
        has_scope = any(cue in compact for cue in _PROJECT_SCOPE_CUES)
        long_explicit_name = bool(alias and len(alias) >= 6 and alias in compact)
        return match if has_scope or long_explicit_name else None

    def _match_ordered_project(self, question: str) -> Any | None:
        """Resolve a resume ordinal after explicit aliases had first refusal."""

        resolver = getattr(self.knowledge_base, "resolve_project_ordinal", None)
        if not callable(resolver):
            return None
        active = self._active_project_memory()
        active_topic_id = active.topic_id if active is not None and active.indexed else ""
        match = resolver(question, active_topic_id=active_topic_id)
        topic = getattr(match, "topic", None) if match is not None else None
        topic_id = str(getattr(topic, "topic_id", "")).strip() if topic is not None else ""
        return match if topic_id else None

    def _match_multiple_indexed_projects(self, question: str) -> tuple[Any, ...]:
        """Resolve only explicit comparison/list questions to multiple topics."""
        matcher = getattr(self.knowledge_base, "match_project_topics", None)
        if not callable(matcher):
            return ()
        compact = _compact_question(question)
        comparison_cue = any(
            marker in compact
            for marker in (
                "区别", "对比", "比较", "相比", "不同", "哪个", "哪一个",
                "分别", "各自", "共同点", "更难", "更复杂",
                "两个项目", "几个项目", "这些项目", "都做了什么", "各做了什么",
            )
        )
        if not comparison_cue:
            return ()
        active = self._active_project_memory()
        active_topic_id = active.topic_id if active is not None and active.indexed else ""
        try:
            matches = tuple(matcher(question, active_topic_id=active_topic_id))
        except TypeError:
            matches = tuple(matcher(question))
        unique: list[Any] = []
        seen: set[str] = set()
        for match in matches:
            topic = getattr(match, "topic", None)
            topic_id = str(getattr(topic, "topic_id", "")).strip()
            if not topic_id or topic_id in seen:
                continue
            seen.add(topic_id)
            unique.append(match)
        return tuple(unique) if len(unique) >= 2 else ()

    def _indexed_project_memory(self, match: Any) -> _ProjectMemory:
        topic = match.topic
        topic_id = str(topic.topic_id)
        key = f"index:{topic_id}"
        memory = self._project_memories.get(key)
        if memory is None:
            memory = _ProjectMemory(
                topic_id=topic_id,
                name=str(getattr(topic, "name", "")).strip() or topic_id,
                indexed=True,
            )
            self._project_memories[key] = memory
        return memory

    def _set_active_project(self, memory: _ProjectMemory) -> None:
        self._active_project_key = (
            f"index:{memory.topic_id}"
            if memory.indexed
            else self._active_project_key
        )

    def _start_transient_project(
        self,
        question: str,
        turn: InterviewTurn,
        references: list[SearchResult],
    ) -> _ProjectMemory:
        self._transient_sequence += 1
        key = f"transient:{self._transient_sequence}"
        memory = _ProjectMemory(
            topic_id="",
            name=question,
            indexed=False,
            anchor_question=question,
            anchor_turn=turn,
            turns=[turn],
            references=_pick_topic_reference(question, references),
        )
        self._project_memories[key] = memory
        self._active_project_key = key
        return memory

    @staticmethod
    def _append_project_turn(
        memory: _ProjectMemory,
        turn: InterviewTurn,
        references: list[SearchResult],
    ) -> None:
        if memory.anchor_turn is None:
            memory.anchor_question = turn.question
            memory.anchor_turn = turn
        memory.turns.append(turn)
        # Keep the immutable identity turn plus a short tail.  This preserves a
        # project across unrelated questions/topic switches without enlarging
        # the prompt sent to DeepSeek.
        if len(memory.turns) > 4:
            tail = [item for item in memory.turns if item is not memory.anchor_turn][-3:]
            memory.turns = [memory.anchor_turn, *tail]
        if not memory.references:
            memory.references = _pick_topic_reference(memory.name or turn.question, references)

    def _search_project(
        self,
        memory: _ProjectMemory,
        query: str,
    ) -> list[SearchResult]:
        search_topic = getattr(self.knowledge_base, "search_topic", None)
        if memory.indexed and callable(search_topic):
            facet_search = getattr(self.knowledge_base, "search_topic_facets", None)
            if callable(facet_search):
                try:
                    groups = tuple(
                        facet_search(
                            memory.topic_id,
                            query,
                            top_k_per_facet=1,
                        )
                    )
                except TypeError:
                    groups = ()
                # A compound request such as “背景、职责、难点和指标” needs one
                # focused hit per aspect. Keep a regular result first so the
                # model still receives the project identity/summary.
                if len(groups) > 1:
                    focused = [
                        result
                        for group in groups
                        for result in getattr(group, "results", ())
                    ]
                    overview = list(search_topic(memory.topic_id, query, top_k=2))
                    return _merge_topic_references(
                        overview[:1],
                        focused,
                        limit=min(7, len(groups) + 1),
                    )
            # Canonical interview KB retrieval uses one project summary, the
            # best two project children, and optionally one generic guidance
            # child when it matches the follow-up.
            return list(search_topic(memory.topic_id, query, top_k=4))
        return list(self.knowledge_base.search(query, top_k=3))

    @staticmethod
    def _project_conversation(
        memory: _ProjectMemory,
        *,
        exclude_turn: InterviewTurn | None = None,
    ) -> list[tuple[str, str]]:
        turns = [turn for turn in memory.turns if turn is not exclude_turn]
        # The explicit context anchor already preserves project identity. One
        # latest relevant Q/A is enough for natural follow-ups and keeps the
        # live prompt small.
        return [(turn.question, turn.answer) for turn in turns[-1:]]

    def _memory_containing_turn(self, turn: InterviewTurn | None) -> _ProjectMemory | None:
        if turn is None:
            return None
        return next(
            (
                memory
                for memory in self._project_memories.values()
                if any(item is turn for item in memory.turns)
            ),
            None,
        )

    def _replace_completed_turn(
        self,
        old: InterviewTurn,
        new: InterviewTurn,
        references: list[SearchResult],
    ) -> None:
        """Replace a late-merged revision without creating a second memory turn."""

        self._turns = [new if turn is old else turn for turn in self._turns]
        self._adjacent_turns = [
            new if turn is old else turn for turn in self._adjacent_turns
        ]
        for memory in self._project_memories.values():
            if not any(turn is old for turn in memory.turns):
                continue
            memory.turns = [new if turn is old else turn for turn in memory.turns]
            if memory.anchor_turn is old:
                memory.anchor_turn = new
                memory.anchor_question = new.question
            if references:
                memory.references = _merge_topic_references(
                    memory.references,
                    references,
                )

    @staticmethod
    def _remove_project_turn(memory: _ProjectMemory, turn: InterviewTurn) -> None:
        memory.turns = [item for item in memory.turns if item is not turn]
        if memory.anchor_turn is turn:
            memory.anchor_turn = memory.turns[0] if memory.turns else None
            memory.anchor_question = (
                memory.anchor_turn.question if memory.anchor_turn is not None else ""
            )

    def _answer_locked(
        self,
        question: str,
        on_delta=None,
        *,
        turn_id: str = "",
        revision: int = 1,
    ) -> tuple[str, list[str]]:
        self._sync_knowledge_identity()
        normalized_question = question.strip()
        replacement_turn = next(
            (
                turn
                for turn in self._turns
                if turn_id and revision > 1 and turn.turn_id == turn_id
            ),
            None,
        )
        if replacement_turn is not None and revision <= replacement_turn.revision:
            # ASR and answer generation run on different threads. A superseded
            # refresh can finish after a newer one during reconnect/retry. The
            # shared UI rejects that stale event, and conversational memory must
            # make the same decision or the next follow-up would silently use
            # an answer the candidate never saw.
            return replacement_turn.answer, []
        effective_turns = [
            turn for turn in self._turns if turn is not replacement_turn
        ]
        replacement_memory = self._memory_containing_turn(replacement_turn)
        # A spoken project name is the strongest signal. Ordinal references
        # are deterministic index metadata and are tried only afterwards, so
        # “第二个项目，也就是玛氏项目” follows the name if the two disagree.
        has_ordinal_reference = has_project_ordinal_reference(normalized_question)
        multi_topic_matches = self._match_multiple_indexed_projects(normalized_question)
        topic_match = None
        if not multi_topic_matches:
            topic_match = self._match_indexed_project(normalized_question)
            if topic_match is None:
                topic_match = self._match_ordered_project(normalized_question)
        unresolved_ordinal = (
            has_ordinal_reference
            and topic_match is None
            and not multi_topic_matches
        )
        multi_project_memories = tuple(
            self._indexed_project_memory(match) for match in multi_topic_matches
        )
        matched_memory = (
            self._indexed_project_memory(topic_match)
            if topic_match is not None
            else None
        )
        active_memory = (
            matched_memory or replacement_memory or self._active_project_memory()
        )
        last_turn_is_project = bool(
            effective_turns
            and active_memory is not None
            and any(effective_turns[-1] is turn for turn in active_memory.turns)
        )
        context_link = classify_context_link(
            normalized_question,
            has_context=bool(effective_turns),
            has_active_project=bool(
                active_memory
                and any(turn is not replacement_turn for turn in active_memory.turns)
            ),
            last_turn_is_project=last_turn_is_project,
        )

        if multi_project_memories:
            # Comparison answers need balanced evidence from every named topic,
            # but must not make either side the implicit subject of the next
            # pronoun. Preserve the previously active project, if any.
            context_link = "independent"

        # An explicitly named, newly indexed project has no conversation to
        # inherit yet.  Treat the question as independent while still limiting
        # retrieval to that normalized project.  This avoids borrowing the
        # previous project's facts during a topic switch.
        if unresolved_ordinal:
            # The interviewer named a position that the current resume cannot
            # resolve. Do not silently borrow the active project or start a
            # transient project from an arbitrary global BM25 hit.
            context_link = "independent"
        elif matched_memory is not None:
            context_link = (
                "project"
                if any(turn is not replacement_turn for turn in matched_memory.turns)
                else "independent"
            )

        has_explicit_context_switch = any(
            marker in _compact_question(normalized_question)
            for marker in _CONTEXT_SWITCH_MARKERS
        )
        fallback_turn = None
        fallback_memory = None
        if (
            context_link == "independent"
            and effective_turns
            and matched_memory is None
            and not multi_project_memories
            and not unresolved_ordinal
            and not has_explicit_context_switch
        ):
            # Project and general-technical turns are both usable anchors for
            # the immediately following question.  This is deliberately a
            # context hint, not a hard routing decision: the answer model sees
            # the previous Q/A and decides whether a self-contained new question
            # should ignore it.
            fallback_turn = effective_turns[-1]
            fallback_memory = self._memory_containing_turn(fallback_turn)

        project_memory = (
            matched_memory
            if matched_memory is not None
            else replacement_memory
            if replacement_memory is not None
            else active_memory
            if context_link == "project"
            else None
        )
        if multi_project_memories:
            project_memory = None
            anchor = ""
            retrieval_query = normalized_question
        elif project_memory is not None:
            project_label = project_memory.name or project_memory.anchor_question
            retrieval_query = f"项目话题：{project_label}\n当前问题：{normalized_question}"
            anchor = (
                project_memory.anchor_question
                if context_link == "project"
                and any(turn is not replacement_turn for turn in project_memory.turns)
                else ""
            )
        elif context_link == "immediate":
            anchor = effective_turns[-1].question
            retrieval_query = normalized_question
        else:
            anchor = (
                fallback_memory.anchor_question
                if fallback_memory is not None
                else fallback_turn.question
                if fallback_turn is not None
                else ""
            )
            retrieval_query = normalized_question

        # An immediate technical challenge already has the exact preceding Q/A.
        # Resume retrieval here both adds latency and can inject an old project's
        # homonymous term (for example Python ``set`` becoming Redis ``SET``).
        use_resume = bool(multi_project_memories) or project_memory is not None or (
            not unresolved_ordinal
            and context_link != "immediate"
            and should_use_resume(normalized_question)
        )
        if multi_project_memories:
            balanced_results: list[SearchResult] = []
            per_project_limit = max(2, 6 // len(multi_project_memories))
            for memory in multi_project_memories:
                project_results = self._search_project(memory, normalized_question)
                balanced_results = _merge_topic_references(
                    balanced_results,
                    project_results[:per_project_limit],
                    limit=8,
                )
            results = balanced_results
        elif project_memory is not None:
            results = self._search_project(project_memory, retrieval_query)
        else:
            results = self.knowledge_base.search(retrieval_query, top_k=3) if use_resume else []
        if (
            project_memory is None
            and fallback_memory is not None
            and fallback_memory.references
        ):
            # One pinned project chunk is enough to preserve project identity
            # for an unforeseen terse follow-up. Avoid a second broad search;
            # the immediately previous answer supplies the detailed context.
            results = _merge_topic_references(
                fallback_memory.references[:1],
                results,
                limit=3,
            )
        if project_memory is not None and project_memory.references:
            # Ambiguous phrases such as “这个项目” contain almost no useful
            # retrieval terms. Pin one chunk from the explicitly named project
            # so a generic BM25 hit from another resume project cannot take over.
            results = _merge_topic_references(project_memory.references, results)
        if (
            context_link == "project"
            and project_memory is not None
            and any(turn is not replacement_turn for turn in project_memory.turns)
        ):
            # The project identity is carried separately by ``anchor``; only
            # the latest relevant Q/A is needed as spoken context.
            recent_context = self._project_conversation(
                project_memory,
                exclude_turn=replacement_turn,
            )
        elif context_link == "immediate":
            # Adjacency is deliberate: an old active project must never override
            # a just-asked algorithm or language question. Keep up to three
            # only the immediately previous turn so context does not grow or
            # cross a topic boundary.
            adjacent = [
                turn for turn in self._adjacent_turns if turn is not replacement_turn
            ][-1:] or [effective_turns[-1]]
            recent_context = [(turn.question, turn.answer) for turn in adjacent]
        elif (
            effective_turns
            and matched_memory is None
            and not multi_project_memories
            and not unresolved_ordinal
            and not has_explicit_context_switch
        ):
            # The deterministic router is used only to select project-scoped
            # retrieval. It must not be allowed to erase conversational
            # meaning when an interviewer uses an unforeseen elliptical form.
            # The answer model always receives the immediately previous turn and can
            # decide whether the current, self-contained question uses it.
            recent_context = [
                (turn.question, turn.answer) for turn in effective_turns[-1:]
            ]
        else:
            recent_context = []
        answer = self.client.answer(
            normalized_question,
            self.style,
            results,
            on_delta=on_delta,
            conversation=recent_context,
            context_anchor=anchor,
        )
        current_turn = InterviewTurn(
            normalized_question,
            answer,
            turn_id=turn_id,
            revision=revision,
        )
        if replacement_turn is not None:
            self._replace_completed_turn(replacement_turn, current_turn, results)
        else:
            self._turns.append(current_turn)
            self._turns = self._turns[-6:]
            if context_link == "immediate":
                self._adjacent_turns.append(current_turn)
                self._adjacent_turns = self._adjacent_turns[-3:]
            else:
                self._adjacent_turns = [current_turn]
        if replacement_turn is not None:
            if matched_memory is not None and matched_memory is not replacement_memory:
                if replacement_memory is not None:
                    self._remove_project_turn(replacement_memory, current_turn)
                self._append_project_turn(matched_memory, current_turn, results)
                self._set_active_project(matched_memory)
            elif matched_memory is not None:
                self._set_active_project(matched_memory)
        elif matched_memory is not None:
            self._append_project_turn(matched_memory, current_turn, results)
            # Switch only after a complete answer.  A failed request for a new
            # project must not leave an empty topic active and make the next
            # pronoun inherit an unrelated older answer.
            self._set_active_project(matched_memory)
        elif context_link == "project" and project_memory is not None:
            self._append_project_turn(project_memory, current_turn, results)
        elif (
            context_link == "independent"
            and not unresolved_ordinal
            and is_project_topic_anchor(normalized_question)
        ):
            self._start_transient_project(normalized_question, current_turn, results)
        sources = list(dict.fromkeys(result.chunk.source for result in results))
        return answer, sources
