import pytest

from interview_assistant.config import AnswerStyle, DeepSeekConfig
from interview_assistant.knowledge import KnowledgeChunk, SearchResult
from interview_assistant.pipeline import InterviewPipeline, is_contextual_followup
from interview_assistant.question_buffer import (
    COMPLETE_DELAY_SECONDS,
    INCOMPLETE_DELAY_SECONDS,
    merge_transcript_parts,
    question_completion_delay,
)


class RecordingKnowledgeBase:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, top_k: int = 4):
        self.queries.append(query)
        if "玛氏" in query:
            text = "## 玛氏准入项目\n使用 LangGraph 编排准入流程。"
            chunk_id = 1
        else:
            text = "Python 字符串分类计数可使用正则表达式和 Counter。"
            chunk_id = 2
        return [SearchResult(KnowledgeChunk(text, "resume.md", chunk_id), 1.0)]


class RecordingClient:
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
                "conversation": list(conversation or []),
                "context_anchor": context_anchor,
                "references": list(references),
            }
        )
        return f"回答：{question}"


def make_pipeline() -> tuple[InterviewPipeline, RecordingClient, RecordingKnowledgeBase]:
    knowledge = RecordingKnowledgeBase()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = RecordingClient()
    pipeline.client = client
    return pipeline, client, knowledge


@pytest.mark.parametrize(
    "question",
    [
        "为什么不用 set 呢？",
        "你为什么不直接用 Counter？",
        "为什么不通过 set 去获取？",
        "不用 set 可以吗？",
        "那为什么？",
        "这样做有什么问题？",
        "时间复杂度呢？",
        "那有什么更合适的方案？",
        "具体原因是什么？",
    ],
)
def test_elliptical_technical_challenges_are_followups(question: str) -> None:
    assert is_contextual_followup(question, has_context=True) is True


def test_elliptical_challenge_without_a_previous_turn_has_nothing_to_follow() -> None:
    assert is_contextual_followup("为什么不用 set 呢？", has_context=False) is False


@pytest.mark.parametrize(
    "question",
    [
        "Set 是什么？",
        "Redis 为什么这么快？",
        "为什么从上一家公司离职？",
        "换个问题，为什么不用 Redis？",
        "下一个问题，Set 是什么？",
    ],
)
def test_self_contained_or_explicitly_switched_questions_are_not_followups(question: str) -> None:
    assert is_contextual_followup(question, has_context=True) is False


def test_technical_followup_uses_immediately_previous_turn_not_stale_project() -> None:
    pipeline, client, _ = make_pipeline()
    project_question = "介绍一下玛氏准入项目"
    coding_question = "一串字符串里有数字、字母和符号，怎么快速统计各自的数量？"

    pipeline.answer(project_question)
    pipeline.answer(coding_question)
    pipeline.answer("为什么不用 set 呢？")

    call = client.calls[-1]
    assert call["context_anchor"] == coding_question
    assert call["conversation"][-1][0] == coding_question
    assert project_question not in [question for question, _ in call["conversation"]]
    assert all("玛氏准入项目" not in item.chunk.text for item in call["references"])


def test_explicit_project_pronoun_still_returns_to_project_after_interruption() -> None:
    pipeline, client, _ = make_pipeline()
    project_question = "介绍一下玛氏准入项目"

    pipeline.answer(project_question)
    pipeline.answer("Set 是什么？")
    pipeline.answer("这个项目为什么用多 Agent？")

    call = client.calls[-1]
    assert call["context_anchor"] == project_question
    assert call["conversation"][0][0] == project_question
    assert "玛氏准入项目" in call["references"][0].chunk.text


def test_immediate_technical_followup_does_not_pollute_saved_project_thread() -> None:
    pipeline, client, _ = make_pipeline()
    project_question = "介绍一下玛氏准入项目"
    coding_question = "一串字符串里有数字、字母和符号，怎么快速统计各自的数量？"
    challenge = "为什么不用 set 呢？"

    pipeline.answer(project_question)
    pipeline.answer(coding_question)
    pipeline.answer(challenge)
    pipeline.answer("这个项目最终效果怎么样？")

    call = client.calls[-1]
    project_context_questions = [question for question, _ in call["conversation"]]
    assert call["context_anchor"] == project_question
    assert project_question in project_context_questions
    assert coding_question not in project_context_questions
    assert challenge not in project_context_questions


def test_explicit_switch_blocks_adjacency_even_after_technical_question() -> None:
    pipeline, client, _ = make_pipeline()
    pipeline.answer("你会怎么实现分布式锁？")
    pipeline.answer("换个问题，为什么不用 Redis？")

    call = client.calls[-1]
    assert call["context_anchor"] == ""
    assert call["conversation"] == []


@pytest.mark.parametrize(
    ("first_fragment", "second_fragment", "merged"),
    [
        ("为什么不通过", "set 去获取呢？", "为什么不通过set 去获取呢？"),
        ("你为什么不用", "set 呢？", "你为什么不用set 呢？"),
    ],
)
def test_split_technical_challenge_waits_and_merges_before_classification(
    first_fragment: str,
    second_fragment: str,
    merged: str,
) -> None:
    assert question_completion_delay(first_fragment) == INCOMPLETE_DELAY_SECONDS
    assert merge_transcript_parts(first_fragment, second_fragment) == merged
    assert question_completion_delay(merged) == COMPLETE_DELAY_SECONDS
