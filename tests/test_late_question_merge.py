import threading
from types import SimpleNamespace

from interview_assistant.bailian import BailianRealtimeAudioService
from interview_assistant.config import AnswerStyle, DeepSeekConfig
from interview_assistant.pipeline import InterviewPipeline
from interview_assistant.question_buffer import QuestionTurnBuffer
from interview_assistant.question_turns import (
    LateQuestionMerger,
    is_late_question_supplement,
)
from interview_assistant.shared_state import SharedInterviewState


def test_first_incomplete_fragment_keeps_adaptive_incomplete_wait() -> None:
    committed: list[str] = []
    arrived = threading.Event()

    def commit(text: str) -> None:
        committed.append(text)
        arrived.set()

    buffer = QuestionTurnBuffer(
        commit,
        incomplete_delay=0.5,
        prioritize_first_fragment=True,
        first_fragment_delay=0.01,
    )
    buffer.start()
    try:
        buffer.add_final("你这个项目主要是")
        assert not arrived.wait(timeout=0.2)
        assert arrived.wait(timeout=0.5)
        assert committed == ["你这个项目主要是"]
    finally:
        buffer.close(flush=False)


def test_late_merger_is_conservative_about_real_followup_questions() -> None:
    assert is_late_question_supplement(
        "你这个项目主要是", "解决什么业务问题？"
    )


def test_late_merger_replaces_explicit_spoken_correction() -> None:
    merger = LateQuestionMerger()
    first = merger.submit("Redis 怎么保证一致性？", arrived_at=10.0)
    corrected = merger.submit("不是 Redis，我说的是 Kafka", arrived_at=11.0)

    assert first is not None and corrected is not None
    assert corrected.turn_id == first.turn_id
    assert corrected.revision == 2
    assert corrected.intent == "correction"
    assert corrected.question == "Kafka 怎么保证一致性？"


def test_explicit_switch_and_cancel_are_control_boundaries() -> None:
    merger = LateQuestionMerger()
    first = merger.submit("介绍一下这个项目", arrived_at=10.0)
    switched = merger.submit("换个问题，说说 LangGraph", arrived_at=11.0)
    cancelled = merger.submit("这题先跳过", arrived_at=12.0)

    assert first is not None and switched is not None and cancelled is not None
    assert switched.turn_id != first.turn_id
    assert switched.question == "说说 LangGraph"
    assert switched.intent == "switch"
    assert switched.supersedes_turn_id == first.turn_id
    assert cancelled.should_answer is False
    assert cancelled.intent == "cancel"
    assert cancelled.supersedes_turn_id == switched.turn_id
    assert is_late_question_supplement(
        "介绍一下这个项目。", "还有你负责的部分。"
    )
    assert not is_late_question_supplement(
        "介绍一下这个项目。", "为什么不用 Redis？"
    )
    assert not is_late_question_supplement(
        "介绍一下这个项目。", "换个问题，说说 LangGraph。"
    )
    assert not is_late_question_supplement(
        "你这个项目主要是", "什么是 Redis？"
    )
    assert not is_late_question_supplement(
        "介绍一下这个项目。", "然后你为什么不用 Redis？"
    )
    assert not is_late_question_supplement(
        "介绍一下这个项目。", "另外怎么保证数据一致性？"
    )
    assert is_late_question_supplement(
        "你这个项目主要是", "解决什么业务问题？"
    )


def test_late_merger_reuses_turn_id_but_expires_after_window() -> None:
    merger = LateQuestionMerger(window_seconds=2.0)
    first = merger.submit("你这个项目主要是", arrived_at=10.0)
    merged = merger.submit("解决什么业务问题？", arrived_at=11.0)
    later = merger.submit("还有技术架构。", arrived_at=14.0)

    assert first is not None and merged is not None and later is not None
    assert merged.turn_id == first.turn_id
    assert merged.revision == 2
    assert merged.question == "你这个项目主要是解决什么业务问题？"
    assert later.turn_id != first.turn_id
    assert later.revision == 1


def test_late_merger_break_sequence_forces_next_asr_final_into_new_turn() -> None:
    merger = LateQuestionMerger(window_seconds=7.0)
    first = merger.submit("你这个项目主要是", arrived_at=10.0)
    assert first is not None

    merger.break_sequence()
    after_manual_boundary = merger.submit("解决什么业务问题？", arrived_at=10.5)

    assert after_manual_boundary is not None
    assert after_manual_boundary.turn_id != first.turn_id
    assert after_manual_boundary.revision == 1
    assert after_manual_boundary.question == "解决什么业务问题？"
    # Already queued revisions still need their counters after the boundary.
    assert merger.latest_revision(first.turn_id) == 1


def test_bailian_first_answer_streams_then_tail_refreshes_same_turn_silently() -> None:
    calls: list[tuple[str, str, int, bool]] = []

    def answer(question, on_delta=None, *, turn_id="", revision=1):
        calls.append((question, turn_id, revision, on_delta is not None))
        if on_delta is not None:
            on_delta("首段答案")
        return f"完整答案 r{revision}", []

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
    )
    service._queue_complete_question("你这个项目主要是")
    worker = threading.Thread(target=service._process_questions)
    worker.start()
    deadline = threading.Event()
    for _ in range(100):
        if calls:
            break
        deadline.wait(0.01)
    assert calls
    service._queue_complete_question("解决什么业务问题？")
    service._question_queue.put(None)
    worker.join(timeout=2)
    assert not worker.is_alive()

    events = service.drain()
    # A refresh streams through an interrupt-only callback: it stays visually
    # silent while remaining cancellable if another correction arrives.
    assert [call[2:] for call in calls] == [(1, True), (2, True)]
    assert calls[0][1] == calls[1][1]
    assert calls[1][0] == "你这个项目主要是解决什么业务问题？"
    assert len([event for event in events if event["kind"] == "answer_start"]) == 1
    merge = next(event for event in events if event["kind"] == "question_merge")
    assert merge["turn_id"] == calls[0][1]
    assert merge["revision"] == 2
    answers = [event for event in events if event["kind"] == "answer"]
    assert [event["revision"] for event in answers] == [1, 2]
    assert [event["delta"] for event in events if event["kind"] == "answer_delta"] == [
        "首段答案"
    ]


def test_bailian_late_merge_reaches_all_viewers_as_one_history_row() -> None:
    shared = SharedInterviewState()

    def answer(question, on_delta=None, *, turn_id="", revision=1):
        if on_delta is not None:
            on_delta("首段立即可见")
        return f"最终回答 r{revision}", []

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
        event_sink=shared.apply_event,
    )
    service._queue_complete_question("这个项目主要是")
    service._queue_complete_question("解决什么业务问题？")
    service._question_queue.put(None)
    service._process_questions()

    snapshot = shared.snapshot()
    assert snapshot["answer_sequence"] == 1
    assert len(snapshot["history"]) == 1
    assert snapshot["history"][0]["question"] == "这个项目主要是解决什么业务问题？"
    assert snapshot["history"][0]["answer"] == "最终回答 r2"
    assert snapshot["history"][0]["revision"] == 2
    assert snapshot["draft_question"] == ""


def test_bailian_coalesces_multiple_waiting_revisions_to_latest_full_question() -> None:
    calls: list[tuple[str, int]] = []

    def answer(question, on_delta=None, *, turn_id="", revision=1):
        calls.append((question, revision))
        return "答案", []

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
    )
    service._queue_complete_question("这个方案主要是")
    service._queue_complete_question("解决并发问题")
    service._queue_complete_question("还有如何保证一致性？")
    service._question_queue.put(None)
    service._process_questions()

    assert [revision for _, revision in calls] == [3]
    assert calls[-1][0] == "这个方案主要是解决并发问题还有如何保证一致性？"


def test_bailian_rejected_revision_never_exposes_question_merge() -> None:
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: ("答案", []),
        question_validator=lambda question: "无效噪声" not in question,
    )
    service._queue_complete_question("这个项目主要是")
    service._queue_complete_question("无效噪声")
    service._question_queue.put(None)
    service._process_questions()

    events = service.drain()
    assert not [event for event in events if event["kind"] == "question_merge"]
    assert len([event for event in events if event["kind"] == "answer"]) == 1


class _NoKnowledge:
    def search(self, _query: str, top_k: int = 3):
        return []


class _IndexedKnowledge(_NoKnowledge):
    def __init__(self) -> None:
        self.topic_queries: list[str] = []
        self.topic = SimpleNamespace(topic_id="shaanxi", name="陕汽项目")

    def match_project_topic(self, text: str):
        if "陕汽" not in text:
            return None
        return SimpleNamespace(
            topic=self.topic,
            matched_alias="陕汽项目",
            score=1.0,
        )

    def search_topic(self, topic_or_id, query: str, top_k: int = 3):
        self.topic_queries.append(str(getattr(topic_or_id, "topic_id", topic_or_id)))
        return []


class _RecordingClient:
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
            }
        )
        return f"回答：{question}"

    def close(self) -> None:
        pass


def test_pipeline_revision_replaces_memory_turn_instead_of_polluting_followup() -> None:
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        _NoKnowledge(),
    )
    client = _RecordingClient()
    pipeline.client = client

    pipeline.answer(
        "字符串中的数字字母和符号怎么统计？",
        turn_id="logical-turn",
        revision=1,
    )
    pipeline.answer(
        "字符串中的数字字母和符号怎么统计？还有各自数量。",
        turn_id="logical-turn",
        revision=2,
    )

    assert len(pipeline.turns) == 1
    assert pipeline.turns[0].revision == 2
    assert pipeline.turns[0].question.endswith("还有各自数量。")
    assert client.calls[1]["conversation"] == []

    pipeline.answer("为什么不用 set 呢？")
    followup_questions = [question for question, _ in client.calls[-1]["conversation"]]
    assert followup_questions == ["字符串中的数字字母和符号怎么统计？还有各自数量。"]


def test_pipeline_ignores_stale_revision_after_newer_answer_won() -> None:
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        _NoKnowledge(),
    )
    client = _RecordingClient()
    pipeline.client = client

    pipeline.answer("第一段问题", turn_id="out-of-order", revision=1)
    newest, _ = pipeline.answer(
        "第一段问题，加上最终补充", turn_id="out-of-order", revision=3
    )
    stale, _ = pipeline.answer(
        "第一段问题，加上过期补充", turn_id="out-of-order", revision=2
    )

    assert len(client.calls) == 2
    assert stale == newest
    assert len(pipeline.turns) == 1
    assert pipeline.turns[0].revision == 3
    assert pipeline.turns[0].question == "第一段问题，加上最终补充"


def test_pipeline_revision_can_migrate_generic_turn_into_newly_named_project() -> None:
    knowledge = _IndexedKnowledge()
    pipeline = InterviewPipeline(
        DeepSeekConfig(api_key="test-key"),
        AnswerStyle(),
        knowledge,
    )
    client = _RecordingClient()
    pipeline.client = client

    pipeline.answer(
        "介绍一下这个项目。",
        turn_id="late-project",
        revision=1,
    )
    assert pipeline.active_project_topic_id == ""

    pipeline.answer(
        "介绍一下这个项目，补充一下，是陕汽项目。",
        turn_id="late-project",
        revision=2,
    )

    assert len(pipeline.turns) == 1
    assert pipeline.active_project_topic_id == "shaanxi"
    pipeline.answer("这个项目的技术架构是什么？")
    assert knowledge.topic_queries[-1] == "shaanxi"
    assert client.calls[-1]["conversation"] == [
        (
            "介绍一下这个项目，补充一下，是陕汽项目。",
            "回答：介绍一下这个项目，补充一下，是陕汽项目。",
        )
    ]
