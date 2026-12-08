import threading
import time
from types import SimpleNamespace

import pytest

from interview_assistant.config import AnswerStyle, DeepSeekConfig
from interview_assistant.knowledge import KnowledgeChunk, SearchResult
from interview_assistant.pipeline import (
    InterviewPipeline,
    InterviewTurn,
    is_contextual_followup,
    is_project_topic_anchor,
)
from interview_assistant.project_topics import resolve_project_ordinal, resolve_project_ordinals


class FakeKnowledgeBase:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.top_ks: list[int] = []

    def search(self, query: str, top_k: int = 4):
        self.queries.append(query)
        self.top_ks.append(top_k)
        return [SearchResult(KnowledgeChunk("星火项目采用分层架构", "resume.md", 0), 1.0)]


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def answer(
        self,
        question,
        style,
        references,
        on_delta=None,
        conversation=None,
        context_anchor="",
    ):
        self.calls.append(
            {
                "question": question,
                "conversation": conversation,
                "context_anchor": context_anchor,
                "references": references,
            }
        )
        return f"回答：{question}"

    def close(self) -> None:
        pass


class IndexedTopicKnowledgeBase:
    """Small stand-in for the normalized project-topic index API."""

    index_version = 2

    def __init__(self) -> None:
        self.index_fingerprint = "resume-revision-a"
        self.generic_queries: list[str] = []
        self.topic_queries: list[tuple[str, str, int]] = []
        self.mars = SimpleNamespace(
            topic_id="mars-access",
            name="玛氏食品工厂人员准入项目",
            display_order=1,
        )
        self.shaanxi = SimpleNamespace(
            topic_id="shaanxi-material",
            name="陕汽物料治理项目",
            display_order=2,
        )

    def match_project_topic(self, text: str):
        compact = text.replace(" ", "").lower()
        matches = []
        if "玛氏" in compact:
            matches.append((self.mars, "玛氏项目"))
        if "陕汽" in compact:
            matches.append((self.shaanxi, "陕汽项目"))
        # Multiple or generic candidates are deliberately low confidence.
        if len(matches) != 1:
            return None
        topic, alias = matches[0]
        return SimpleNamespace(topic=topic, matched_alias=alias, score=1.0)

    def resolve_project_ordinal(self, text: str, *, active_topic_id: str = ""):
        return resolve_project_ordinal(
            text,
            (self.mars, self.shaanxi),
            active_topic_id=active_topic_id,
        )

    def resolve_project_ordinals(self, text: str, *, active_topic_id: str = ""):
        return resolve_project_ordinals(
            text,
            (self.mars, self.shaanxi),
            active_topic_id=active_topic_id,
        )

    def match_project_topics(self, text: str, *, active_topic_id: str = ""):
        compact = text.replace(" ", "").lower()
        matches = []
        if "玛氏" in compact:
            matches.append(SimpleNamespace(topic=self.mars, matched_alias="玛氏项目", score=1.0))
        if "陕汽" in compact:
            matches.append(SimpleNamespace(topic=self.shaanxi, matched_alias="陕汽项目", score=1.0))
        for match in self.resolve_project_ordinals(text, active_topic_id=active_topic_id):
            if all(item.topic.topic_id != match.topic.topic_id for item in matches):
                matches.append(match)
        return tuple(matches)

    def search_topic(self, topic_or_id, query: str, top_k: int = 4):
        topic_id = getattr(topic_or_id, "topic_id", topic_or_id)
        self.topic_queries.append((topic_id, query, top_k))
        if topic_id == self.mars.topic_id:
            return [
                SearchResult(
                    KnowledgeChunk("玛氏项目负责工厂人员准入。", "resume.md", 1),
                    5.0,
                ),
                SearchResult(
                    KnowledgeChunk("玛氏项目使用 LangGraph 编排。", "project-notes.md", 2),
                    4.0,
                ),
            ][:top_k]
        return [
            SearchResult(
                KnowledgeChunk("陕汽项目治理物料主数据。", "resume.md", 3),
                5.0,
            ),
            SearchResult(
                KnowledgeChunk("陕汽项目补充实施手稿。", "project-notes.md", 4),
                4.0,
            ),
        ][:top_k]

    def search(self, query: str, top_k: int = 4):
        self.generic_queries.append(query)
        return [
            SearchResult(KnowledgeChunk("通用资料。", "resume.md", 0), 1.0)
        ][:top_k]


def test_short_project_followup_inherits_project_anchor_for_retrieval() -> None:
    knowledge = FakeKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下星火推荐项目做了什么")
    pipeline.answer("项目技术架构是什么？")

    assert "介绍一下星火推荐项目做了什么" in knowledge.queries[-1]
    assert "项目技术架构是什么" in knowledge.queries[-1]
    assert client.calls[-1]["context_anchor"] == "介绍一下星火推荐项目做了什么"
    assert client.calls[-1]["conversation"] == [
        ("介绍一下星火推荐项目做了什么", "回答：介绍一下星火推荐项目做了什么")
    ]
    assert knowledge.top_ks == [3, 3]


def test_empty_knowledge_results_still_stream_one_immediate_answer() -> None:
    class EmptyKnowledgeBase:
        def search(self, query: str, top_k: int = 4):
            return []

    class StreamingClient(FakeClient):
        def answer(
            self,
            question,
            style,
            references,
            on_delta=None,
            conversation=None,
            context_anchor="",
        ):
            self.calls.append(
                {
                    "question": question,
                    "conversation": conversation,
                    "context_anchor": context_anchor,
                    "references": references,
                }
            )
            if on_delta is not None:
                on_delta("先说结论。")
            return "先说结论。再给可执行思路。"

    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        EmptyKnowledgeBase(),
    )
    client = StreamingClient()
    pipeline.client = client
    deltas: list[str] = []

    answer, sources = pipeline.answer(
        "这个项目的技术架构怎么设计？",
        on_delta=deltas.append,
    )

    assert len(client.calls) == 1
    assert client.calls[0]["references"] == []
    assert deltas == ["先说结论。"]
    assert answer == "先说结论。再给可执行思路。"
    assert sources == []


def test_independent_question_sees_project_anchor_but_remains_self_contained() -> None:
    knowledge = FakeKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下星火推荐项目做了什么")
    pipeline.answer("LangGraph 是什么？")

    assert client.calls[-1]["context_anchor"] == "介绍一下星火推荐项目做了什么"
    assert client.calls[-1]["conversation"] == [
        ("介绍一下星火推荐项目做了什么", "回答：介绍一下星火推荐项目做了什么")
    ]
    assert [item.chunk.text for item in client.calls[-1]["references"]] == [
        "星火项目采用分层架构"
    ]
    assert len(knowledge.queries) == 1


def test_followup_detection_requires_existing_context() -> None:
    assert is_contextual_followup("项目技术架构是什么？", has_context=True) is True
    assert is_contextual_followup("项目技术架构是什么？", has_context=False) is False
    assert is_contextual_followup("换个问题，LangGraph 是什么？", has_context=True) is False


@pytest.mark.parametrize(
    "question",
    [
        "效果呢？",
        "上线了吗？",
        "实际落地了吗？",
        "怎么量化的？",
        "成本呢？",
        "遇到并发问题了吗？",
        "你刚提到的 Rerank 是怎么评估的？",
    ],
)
def test_real_project_followups_keep_omitted_subject(question: str) -> None:
    assert is_contextual_followup(question, has_context=True) is True


def test_short_effect_followup_uses_active_project_memory() -> None:
    knowledge = FakeKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    anchor = "介绍一下星火推荐项目做了什么"
    pipeline.answer(anchor)
    pipeline.answer("效果呢？")

    assert client.calls[-1]["context_anchor"] == anchor
    assert client.calls[-1]["conversation"] == [(anchor, f"回答：{anchor}")]


def test_contextual_followup_keeps_only_latest_relevant_turn() -> None:
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        FakeKnowledgeBase(),
    )
    client = FakeClient()
    pipeline.client = client

    questions = [
        "介绍一下星火推荐项目做了什么",
        "项目技术架构是什么？",
        "具体怎么实现？",
        "有什么难点？",
        "怎么解决的？",
    ]
    for question in questions:
        pipeline.answer(question)

    assert [question for question, _ in client.calls[-1]["conversation"]] == [questions[3]]


def test_project_memory_survives_unrelated_questions() -> None:
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        FakeKnowledgeBase(),
    )
    client = FakeClient()
    pipeline.client = client

    project_questions = [
        "介绍一下星火推荐项目做了什么",
        "项目技术架构是什么？",
        "其中最大的难点是什么？",
    ]
    for question in project_questions:
        pipeline.answer(question)
    pipeline.answer("LangGraph 是什么？")
    pipeline.answer("为什么从上一家公司离职？")
    pipeline.answer("这个项目最终效果怎么样？")

    last_call = client.calls[-1]
    assert last_call["context_anchor"] == project_questions[0]
    assert [question for question, _ in last_call["conversation"]] == [project_questions[-1]]


def test_new_project_replaces_active_project_memory() -> None:
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        FakeKnowledgeBase(),
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下星火推荐项目做了什么")
    pipeline.answer("介绍一下你负责的知识库项目")
    pipeline.answer("这个项目的技术架构是什么？")

    assert client.calls[-1]["context_anchor"] == "介绍一下你负责的知识库项目"
    assert [question for question, _ in client.calls[-1]["conversation"]] == [
        "介绍一下你负责的知识库项目"
    ]


def test_only_explicit_project_questions_start_project_memory() -> None:
    assert is_project_topic_anchor("介绍一下你负责的 RAG 项目") is True
    assert is_project_topic_anchor("你为什么从上一家公司离职？") is False
    assert is_project_topic_anchor("做一下自我介绍") is False
    assert is_project_topic_anchor("LangGraph 是什么？") is False


class SwitchingKnowledgeBase:
    """Simulate ambiguous follow-up retrieval drifting to another project."""

    def __init__(self) -> None:
        self.calls = 0

    def search(self, query: str, top_k: int = 4):
        self.calls += 1
        if self.calls == 1:
            return [
                SearchResult(
                    KnowledgeChunk(
                        "## 一、玛氏食品工厂人员准入项目\n使用 LangGraph 编排准入流程。",
                        "resume.md",
                        1,
                    ),
                    8.0,
                ),
                SearchResult(
                    KnowledgeChunk("多个项目的通用介绍。", "resume.md", 0),
                    12.0,
                ),
            ]
        return [
            SearchResult(
                KnowledgeChunk("## 二、陕汽物料治理项目\n治理器件主数据。", "resume.md", 8),
                20.0,
            )
        ]


def test_ambiguous_project_pronoun_keeps_original_project_identity() -> None:
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        SwitchingKnowledgeBase(),
    )
    client = FakeClient()
    pipeline.client = client

    questions = [
        "介绍一下玛氏的项目",
        "这个项目为什么使用多 Agent？",
        "Agent 之间具体怎么协作？",
        "中间遇到过什么难点？",
        "LangGraph 是什么？",
        "介绍一下这个项目",
    ]
    for question in questions:
        pipeline.answer(question)

    last_call = client.calls[-1]
    assert last_call["context_anchor"] == questions[0]
    assert last_call["conversation"][0][0] == questions[1]
    assert "玛氏食品工厂人员准入项目" in last_call["references"][0].chunk.text
    assert "陕汽物料治理项目" in last_call["references"][1].chunk.text


def test_new_explicit_project_replaces_pinned_project_reference() -> None:
    knowledge = SwitchingKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下玛氏的项目")
    pipeline.answer("介绍一下陕汽物料治理项目")
    pipeline.answer("这个项目做了什么？")

    last_call = client.calls[-1]
    assert last_call["context_anchor"] == "介绍一下陕汽物料治理项目"
    assert "陕汽物料治理项目" in last_call["references"][0].chunk.text


def test_indexed_topic_scopes_retrieval_across_resume_and_project_notes() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    _, sources = pipeline.answer("介绍一下玛氏食品工厂人员准入项目")
    pipeline.answer("这个项目的技术架构是什么？")

    assert pipeline.active_project_topic_id == "mars-access"
    assert pipeline.active_project_topic_name == "玛氏食品工厂人员准入项目"
    assert sources == ["resume.md", "project-notes.md"]
    assert [item[0] for item in knowledge.topic_queries] == ["mars-access", "mars-access"]
    assert client.calls[-1]["context_anchor"] == "介绍一下玛氏食品工厂人员准入项目"
    assert [question for question, _ in client.calls[-1]["conversation"]] == [
        "介绍一下玛氏食品工厂人员准入项目"
    ]


def test_named_topic_survives_interruption_and_switches_back_from_another_project() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    mars_question = "介绍一下玛氏项目"
    pipeline.answer(mars_question)
    pipeline.answer("LangGraph 是什么？")
    pipeline.answer("介绍一下陕汽物料治理项目")
    pipeline.answer("回到玛氏项目，项目架构是什么？")

    last_call = client.calls[-1]
    assert pipeline.active_project_topic_id == "mars-access"
    assert last_call["context_anchor"] == mars_question
    assert [question for question, _ in last_call["conversation"]] == [mars_question]
    assert all(result.chunk.source in {"resume.md", "project-notes.md"} for result in last_call["references"])
    assert "玛氏" in last_call["references"][0].chunk.text


def test_aliases_for_one_indexed_project_reuse_the_same_topic_memory() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    first_question = "介绍一下陕汽物料治理项目"
    pipeline.answer(first_question)
    pipeline.answer("陕汽项目后来怎么优化的？")

    assert pipeline.active_project_topic_id == "shaanxi-material"
    assert client.calls[-1]["context_anchor"] == first_question
    assert client.calls[-1]["conversation"][0][0] == first_question
    assert [topic_id for topic_id, _, _ in knowledge.topic_queries] == [
        "shaanxi-material",
        "shaanxi-material",
    ]


def test_project_ordinal_routes_to_scoped_retrieval_and_becomes_active() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下第二个项目")
    pipeline.answer("这个项目的技术架构是什么？")

    assert pipeline.active_project_topic_id == "shaanxi-material"
    assert [topic_id for topic_id, _, _ in knowledge.topic_queries] == [
        "shaanxi-material",
        "shaanxi-material",
    ]
    assert client.calls[-1]["context_anchor"] == "介绍一下第二个项目"
    assert client.calls[-1]["conversation"] == [
        ("介绍一下第二个项目", "回答：介绍一下第二个项目")
    ]


def test_terse_architecture_followup_keeps_ordered_project_context() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    first_question = "第一个项目架构"
    pipeline.answer(first_question)
    pipeline.answer("技术架构呢")

    assert pipeline.active_project_topic_id == "mars-access"
    assert [topic_id for topic_id, _, _ in knowledge.topic_queries] == ["mars-access"]
    assert client.calls[-1]["context_anchor"] == first_question
    assert client.calls[-1]["conversation"] == [
        (first_question, f"回答：{first_question}")
    ]
    assert client.calls[-1]["references"][0].chunk.text.startswith("玛氏项目")
    assert knowledge.generic_queries == []


def test_explicit_project_name_wins_over_conflicting_ordinal() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下第二个项目，也就是玛氏项目")

    assert pipeline.active_project_topic_id == "mars-access"
    assert knowledge.topic_queries[0][0] == "mars-access"


def test_invalid_ordinal_does_not_guess_and_multi_project_comparison_is_balanced() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下玛氏项目")
    topic_calls = len(knowledge.topic_queries)
    generic_calls = len(knowledge.generic_queries)
    pipeline.answer("介绍一下第三个项目")
    pipeline.answer("第一个项目和第二个项目有什么区别？")

    assert pipeline.active_project_topic_id == "mars-access"
    assert [call[0] for call in knowledge.topic_queries[topic_calls:]] == [
        "mars-access",
        "shaanxi-material",
    ]
    assert len(knowledge.generic_queries) == generic_calls
    assert client.calls[-1]["context_anchor"] == ""
    assert client.calls[-1]["conversation"] == []
    assert {item.chunk.chunk_id for item in client.calls[-1]["references"]} == {1, 2, 3, 4}


def test_named_multi_project_comparison_retrieves_both_without_switching_active() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下玛氏项目")
    pipeline.answer("比较玛氏项目和陕汽项目的架构与难点")

    assert pipeline.active_project_topic_id == "mars-access"
    assert [call[0] for call in knowledge.topic_queries[-2:]] == [
        "mars-access",
        "shaanxi-material",
    ]
    assert {item.chunk.chunk_id for item in client.calls[-1]["references"]} == {1, 2, 3, 4}


def test_explicit_same_topic_question_keeps_context_even_without_pronoun() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    first_question = "介绍一下玛氏项目"
    pipeline.answer(first_question)
    pipeline.answer("玛氏项目有哪些难点？")

    assert client.calls[-1]["context_anchor"] == first_question
    assert client.calls[-1]["conversation"][0][0] == first_question


def test_short_company_alias_without_project_scope_is_not_bound() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("玛氏是什么公司？")

    assert pipeline.active_project_topic_id == ""
    assert knowledge.topic_queries == []
    assert client.calls[-1]["context_anchor"] == ""


def test_failed_new_project_answer_does_not_switch_active_topic() -> None:
    class FailNewProjectOnce(FakeClient):
        def answer(self, question, *args, **kwargs):
            if "陕汽" in question:
                raise RuntimeError("temporary model failure")
            return super().answer(question, *args, **kwargs)

    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FailNewProjectOnce()
    pipeline.client = client

    mars_question = "介绍一下玛氏项目"
    pipeline.answer(mars_question)
    with pytest.raises(RuntimeError, match="temporary model failure"):
        pipeline.answer("介绍一下陕汽项目")
    pipeline.answer("这个项目最后取得了什么效果？")

    assert pipeline.active_project_topic_id == "mars-access"
    assert client.calls[-1]["context_anchor"] == mars_question
    assert client.calls[-1]["conversation"][0][0] == mars_question


def test_index_revision_change_discards_all_old_resume_conversation() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下玛氏项目")
    knowledge.index_fingerprint = "replacement-resume-revision-b"
    pipeline.answer("这个项目的技术架构是什么？")

    assert pipeline.active_project_topic_id == ""
    assert pipeline.turns == (
        InterviewTurn("这个项目的技术架构是什么？", "回答：这个项目的技术架构是什么？"),
    )
    assert client.calls[-1]["context_anchor"] == ""
    assert client.calls[-1]["conversation"] == []
    assert knowledge.topic_queries == [
        (
            "mars-access",
            "项目话题：玛氏食品工厂人员准入项目\n当前问题：介绍一下玛氏项目",
            4,
        )
    ]


def test_low_confidence_generic_project_does_not_claim_an_index_topic() -> None:
    knowledge = IndexedTopicKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = FakeClient()
    pipeline.client = client

    pipeline.answer("介绍一下你做过的项目")
    pipeline.answer("这个项目最大的难点是什么？")

    assert pipeline.active_project_topic_id == ""
    assert knowledge.topic_queries == []
    assert len(client.calls) == 2
    assert client.calls[-1]["context_anchor"] == "介绍一下你做过的项目"


def test_concurrent_answers_are_serialized_to_keep_turn_order() -> None:
    class BlockingClient(FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.first_entered = threading.Event()
            self.release_first = threading.Event()

        def answer(self, question, *args, **kwargs):
            if question == "第一题":
                self.first_entered.set()
                assert self.release_first.wait(timeout=1)
            return super().answer(question, *args, **kwargs)

    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        FakeKnowledgeBase(),
    )
    client = BlockingClient()
    pipeline.client = client
    first = threading.Thread(target=lambda: pipeline.answer("第一题"))
    second = threading.Thread(target=lambda: pipeline.answer("第二题"))

    first.start()
    assert client.first_entered.wait(timeout=1)
    second.start()
    time.sleep(0.03)
    assert client.calls == []

    client.release_first.set()
    first.join(timeout=1)
    second.join(timeout=1)
    assert not first.is_alive()
    assert not second.is_alive()
    assert [call["question"] for call in client.calls] == ["第一题", "第二题"]


def test_pipeline_close_waits_for_inflight_stream() -> None:
    class CloseAwareClient(FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()
            self.closed = threading.Event()

        def answer(self, question, *args, **kwargs):
            self.entered.set()
            assert self.release.wait(timeout=1)
            return super().answer(question, *args, **kwargs)

        def close(self) -> None:
            self.closed.set()

    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        FakeKnowledgeBase(),
    )
    client = CloseAwareClient()
    pipeline.client = client
    answering = threading.Thread(target=lambda: pipeline.answer("问题"))
    closing = threading.Thread(target=pipeline.close)

    answering.start()
    assert client.entered.wait(timeout=1)
    closing.start()
    time.sleep(0.03)
    assert not client.closed.is_set()

    client.release.set()
    answering.join(timeout=1)
    closing.join(timeout=1)
    assert client.closed.is_set()
