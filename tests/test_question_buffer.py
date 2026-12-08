import threading
import time

from interview_assistant.question_buffer import (
    AMBIGUOUS_DELAY_SECONDS,
    COMPLETE_DELAY_SECONDS,
    INCOMPLETE_DELAY_SECONDS,
    QuestionTurnBuffer,
    is_filler_fragment,
    looks_incomplete,
    merge_transcript_parts,
    question_completion_delay,
)


def test_completion_classifier_keeps_complete_question_fast() -> None:
    assert question_completion_delay("什么是 BM25？") == COMPLETE_DELAY_SECONDS
    assert question_completion_delay("这个功能是怎么实现的") == COMPLETE_DELAY_SECONDS
    assert looks_incomplete("你这个项目主要是") is True
    assert looks_incomplete("我想问一下你这个项目当时") is True
    assert question_completion_delay("你这个项目主要是") == INCOMPLETE_DELAY_SECONDS


def test_merge_supports_cumulative_and_overlapping_transcripts() -> None:
    assert merge_transcript_parts(
        "这个项目的技术架构是什么",
        "这个项目的技术架构是什么，为什么这样设计？",
    ) == "这个项目的技术架构是什么，为什么这样设计？"
    assert merge_transcript_parts("项目里主要用了", "用了哪些技术？") == "项目里主要用了哪些技术？"


def test_filler_fragments_are_not_questions() -> None:
    assert is_filler_fragment("呃，我想一下……") is True
    assert is_filler_fragment("解决什么业务问题？") is False


def test_speech_restart_merges_split_question_and_commits_once() -> None:
    committed: list[str] = []
    arrived = threading.Event()

    def commit(text: str) -> None:
        committed.append(text)
        arrived.set()

    buffer = QuestionTurnBuffer(
        commit,
        complete_delay=0.01,
        ambiguous_delay=0.03,
        incomplete_delay=0.12,
    )
    buffer.start()
    try:
        buffer.add_final("你这个项目主要是")
        time.sleep(0.02)
        assert buffer.note_speech_started() is True
        time.sleep(0.13)
        assert committed == []

        buffer.add_final("解决什么业务问题？")
        assert arrived.wait(timeout=0.5)
        assert committed == ["你这个项目主要是解决什么业务问题？"]
    finally:
        buffer.close(flush=False)


def test_incomplete_fragment_eventually_flushes_once() -> None:
    committed: list[str] = []
    arrived = threading.Event()

    def commit(text: str) -> None:
        committed.append(text)
        arrived.set()

    buffer = QuestionTurnBuffer(
        commit,
        complete_delay=0.01,
        ambiguous_delay=0.02,
        incomplete_delay=0.04,
    )
    buffer.start()
    try:
        buffer.add_final("你这个项目主要是")
        assert arrived.wait(timeout=0.5)
        time.sleep(0.03)
        assert committed == ["你这个项目主要是"]
    finally:
        buffer.close(flush=False)


def test_complete_first_fragment_still_uses_low_latency_priority() -> None:
    committed: list[str] = []
    arrived = threading.Event()

    def commit(text: str) -> None:
        committed.append(text)
        arrived.set()

    buffer = QuestionTurnBuffer(
        commit,
        complete_delay=0.3,
        incomplete_delay=0.5,
        prioritize_first_fragment=True,
        first_fragment_delay=0.01,
    )
    buffer.start()
    try:
        buffer.add_final("什么是 BM25？")
        assert arrived.wait(timeout=0.2)
        assert committed == ["什么是 BM25？"]
    finally:
        buffer.close(flush=False)


def test_speech_stop_restores_timer_when_restart_has_no_final() -> None:
    committed: list[str] = []
    arrived = threading.Event()

    def commit(text: str) -> None:
        committed.append(text)
        arrived.set()

    buffer = QuestionTurnBuffer(commit, incomplete_delay=0.04)
    buffer.start()
    try:
        buffer.add_final("你这个项目主要是")
        assert buffer.note_speech_started() is True
        assert not arrived.wait(timeout=0.08)
        assert buffer.note_speech_stopped() is True
        assert arrived.wait(timeout=0.3)
        assert committed == ["你这个项目主要是"]
    finally:
        buffer.close(flush=False)
