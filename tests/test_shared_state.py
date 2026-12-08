import time

from interview_assistant.shared_state import SharedInterviewState, is_remote_client_address


def test_shared_snapshot_is_deep_copied_for_viewers() -> None:
    shared = SharedInterviewState()
    history = [
        {"id": 1, "time": "10:00", "question": "什么是 BM25？", "answer": "答案", "sources": []}
    ]

    shared.publish(history=history, listener_status="正在监听")
    history[0]["answer"] = "被外部修改"
    first = shared.snapshot()
    first["history"][0]["answer"] = "被查看端修改"
    second = shared.snapshot()

    assert second["history"][0]["answer"] == "答案"
    assert second["listener_status"] == "正在监听"
    assert second["updated_at"] > 0


def test_only_non_loopback_addresses_enter_viewer_mode() -> None:
    assert is_remote_client_address(None) is False
    assert is_remote_client_address("127.0.0.1") is False
    assert is_remote_client_address("::1") is False
    assert is_remote_client_address("::ffff:127.0.0.1") is False
    assert is_remote_client_address("mock_ip_address") is False
    assert is_remote_client_address("192.168.1.18") is True


def test_legacy_seed_import_cannot_overwrite_authoritative_answers() -> None:
    shared = SharedInterviewState()
    assert shared.import_seed_if_pristine(
        {
            "history": [
                {"id": 2, "question": "旧网页问题", "answer": "旧网页答案", "sources": []}
            ],
            "answer_sequence": 2,
        }
    ) is True
    shared.record_answer({"question": "后台问题", "answer": "后台答案"})

    imported = shared.import_seed_if_pristine(
        {
            "history": [
                {"id": 1, "question": "更旧问题", "answer": "更旧答案", "sources": []}
            ],
            "answer_sequence": 1,
        }
    )

    assert imported is False
    snapshot = shared.snapshot()
    assert snapshot["answer_sequence"] == 3
    assert [item["question"] for item in snapshot["history"]] == ["后台问题", "旧网页问题"]


def test_late_question_revision_reuses_history_id_and_position() -> None:
    shared = SharedInterviewState()
    shared.apply_event(
        {
            "kind": "answer_start",
            "turn_id": "speech-turn-1",
            "revision": 1,
            "question": "你这个项目主要做了什么",
        }
    )
    shared.apply_event(
        {
            "kind": "answer_delta",
            "turn_id": "speech-turn-1",
            "revision": 1,
            "delta": "第一段",
        }
    )
    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "speech-turn-1",
            "revision": 1,
            "question": "你这个项目主要做了什么",
            "text": "首段快速答案",
        }
    )
    shared.record_answer({"question": "另一道旧问题", "answer": "旧答案"})

    first = shared.snapshot()
    original_id = first["history"][1]["id"]
    sequence = first["answer_sequence"]
    shared.apply_event(
        {
            "kind": "question_merge",
            "turn_id": "speech-turn-1",
            "revision": 2,
            "is_revision": True,
            "question": "你这个项目主要做了什么，技术难点是什么",
        }
    )
    during = shared.snapshot()

    assert during["answer_sequence"] == sequence
    assert len(during["history"]) == 2
    assert during["history"][1]["id"] == original_id
    assert during["history"][1]["answer"] == "首段快速答案"
    assert during["history"][1]["revision_pending"] is True
    assert during["draft_revision_of"] == original_id

    shared.apply_event(
        {
            "kind": "answer_delta",
            "turn_id": "speech-turn-1",
            "revision": 2,
            "is_revision": True,
            "question": "你这个项目主要做了什么，技术难点是什么",
            "delta": "修订首段",
        }
    )
    streaming = shared.snapshot()
    assert streaming["history"][1]["id"] == original_id
    assert streaming["history"][1]["answer"] == "修订首段"
    assert len(streaming["history"]) == 2

    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "speech-turn-1",
            "revision": 2,
            "is_revision": True,
            "question": "你这个项目主要做了什么，技术难点是什么",
            "text": "合并问题后的完整答案",
        }
    )
    final = shared.snapshot()

    assert final["answer_sequence"] == sequence
    assert [item["id"] for item in final["history"]] == [sequence, original_id]
    assert final["history"][1]["question"] == "你这个项目主要做了什么，技术难点是什么"
    assert final["history"][1]["answer"] == "合并问题后的完整答案"
    assert final["history"][1]["revision"] == 2
    assert final["draft_question"] == ""
    assert final["draft_revision_of"] is None


def test_stale_first_pass_cannot_erase_newer_revision_draft_or_answer() -> None:
    shared = SharedInterviewState()
    shared.apply_event(
        {
            "kind": "answer_start",
            "turn_id": "turn-race",
            "revision": 1,
            "question": "请介绍这个项目",
        }
    )
    shared.apply_event(
        {
            "kind": "question_merge",
            "turn_id": "turn-race",
            "revision": 2,
            "question": "请介绍这个项目，以及你负责的部分",
        }
    )
    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "turn-race",
            "revision": 1,
            "question": "请介绍这个项目",
            "text": "快速答案",
        }
    )

    raced = shared.snapshot()
    assert len(raced["history"]) == 1
    assert raced["draft_question"] == "请介绍这个项目，以及你负责的部分"
    assert raced["draft_revision"] == 2
    assert raced["draft_revision_of"] == raced["history"][0]["id"]

    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "turn-race",
            "revision": 2,
            "question": "请介绍这个项目，以及你负责的部分",
            "text": "修订答案",
        }
    )
    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "turn-race",
            "revision": 1,
            "question": "请介绍这个项目",
            "text": "迟到的旧答案",
        }
    )

    final = shared.snapshot()
    assert len(final["history"]) == 1
    assert final["history"][0]["question"] == "请介绍这个项目，以及你负责的部分"
    assert final["history"][0]["answer"] == "修订答案"
    assert final["history"][0]["revision"] == 2


def test_failed_late_refresh_keeps_fast_answer_and_does_not_add_error_row() -> None:
    shared = SharedInterviewState()
    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "turn-failure",
            "revision": 1,
            "question": "第一段问题",
            "text": "可用的首段答案",
        }
    )
    answer_id = shared.snapshot()["history"][0]["id"]
    shared.apply_event(
        {
            "kind": "question_merge",
            "turn_id": "turn-failure",
            "revision": 2,
            "question": "第一段问题，迟到的补充",
        }
    )
    shared.apply_event(
        {
            "kind": "answer_failed",
            "turn_id": "turn-failure",
            "revision": 2,
            "is_revision": True,
            "message": "临时网络错误",
        }
    )

    snapshot = shared.snapshot()
    assert len(snapshot["history"]) == 1
    assert snapshot["history"][0]["id"] == answer_id
    assert snapshot["history"][0]["answer"] == "可用的首段答案"
    assert snapshot["history"][0]["refresh_failure_message"] == "临时网络错误"
    assert snapshot["draft_question"] == ""
    assert "已保留首段答案" in snapshot["listener_status"]


def test_failed_late_refresh_with_partial_keeps_partial_in_same_row() -> None:
    shared = SharedInterviewState()
    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "turn-partial-failure",
            "revision": 1,
            "question": "第一段问题",
            "text": "首段完整答案",
        }
    )
    answer_id = shared.snapshot()["history"][0]["id"]
    shared.apply_event(
        {
            "kind": "question_merge",
            "turn_id": "turn-partial-failure",
            "revision": 2,
            "question": "第一段问题，完整补充",
        }
    )
    shared.apply_event(
        {
            "kind": "answer_delta",
            "turn_id": "turn-partial-failure",
            "revision": 2,
            "delta": "已经生成的修订部分",
        }
    )
    shared.apply_event(
        {
            "kind": "answer_failed",
            "turn_id": "turn-partial-failure",
            "revision": 2,
            "message": "连接断开",
        }
    )

    snapshot = shared.snapshot()
    assert len(snapshot["history"]) == 1
    assert snapshot["history"][0]["id"] == answer_id
    assert snapshot["history"][0]["answer"] == "已经生成的修订部分"
    assert snapshot["history"][0]["failed"] is True
    assert snapshot["history"][0]["failure_message"] == "连接断开"
    assert "已保留生成内容" in snapshot["listener_status"]


def test_legacy_events_without_turn_id_remain_append_only() -> None:
    shared = SharedInterviewState()
    for question in ("问题一", "问题二"):
        shared.apply_event({"kind": "answer_start", "question": question})
        shared.apply_event({"kind": "answer", "question": question, "text": "答案"})

    snapshot = shared.snapshot()
    assert snapshot["answer_sequence"] == 2
    assert [item["question"] for item in snapshot["history"]] == ["问题二", "问题一"]
    assert snapshot["state_revision"] >= 4


def test_manual_origin_flows_through_streaming_draft_and_final_history() -> None:
    shared = SharedInterviewState()
    shared.apply_event(
        {"kind": "transcript_partial", "text": "面试官还在说的语音片段"}
    )
    shared.apply_event(
        {
            "kind": "answer_start",
            "turn_id": "manual-turn-1",
            "origin": "manual",
            "question": "请解释一下 RAG",
        }
    )

    started = shared.snapshot()
    assert started["draft_origin"] == "manual"
    assert started["draft_question"] == "请解释一下 RAG"
    assert started["live_transcript"] == "面试官还在说的语音片段"

    shared.apply_event(
        {
            "kind": "answer_delta",
            "turn_id": "manual-turn-1",
            "origin": "manual",
            "delta": "RAG 会先检索，",
        }
    )
    streaming = shared.snapshot()
    assert streaming["draft_origin"] == "manual"
    assert streaming["draft_answer"] == "RAG 会先检索，"

    shared.apply_event(
        {
            "kind": "answer",
            "turn_id": "manual-turn-1",
            "origin": "manual",
            "question": "请解释一下 RAG",
            "text": "RAG 会先检索，再生成。",
        }
    )
    final = shared.snapshot()
    assert final["history"][0]["origin"] == "manual"
    assert final["history"][0]["turn_id"] == "manual-turn-1"
    assert final["draft_question"] == ""
    assert final["draft_origin"] == "asr"


def test_manual_origin_is_preserved_when_generation_fails() -> None:
    shared = SharedInterviewState()
    shared.apply_event(
        {
            "kind": "answer_start",
            "turn_id": "manual-turn-failed",
            "origin": "manual",
            "question": "手动补问",
        }
    )
    shared.apply_event(
        {
            "kind": "answer_delta",
            "turn_id": "manual-turn-failed",
            "origin": "manual",
            "delta": "已经生成的部分",
        }
    )
    shared.apply_event(
        {
            "kind": "answer_failed",
            "turn_id": "manual-turn-failed",
            "origin": "manual",
            "question": "手动补问",
            "message": "网络中断",
        }
    )

    snapshot = shared.snapshot()
    assert snapshot["history"][0]["origin"] == "manual"
    assert snapshot["history"][0]["failed"] is True
    assert snapshot["history"][0]["answer"] == "已经生成的部分"


def test_missing_origin_defaults_to_asr_for_draft_and_history() -> None:
    shared = SharedInterviewState()
    shared.apply_event({"kind": "answer_start", "question": "语音问题"})
    assert shared.snapshot()["draft_origin"] == "asr"

    shared.apply_event(
        {"kind": "answer", "question": "语音问题", "text": "语音答案"}
    )
    assert shared.snapshot()["history"][0]["origin"] == "asr"


def test_overlay_publisher_backs_off_after_persistent_write_failure() -> None:
    class FailingChannel:
        def __init__(self) -> None:
            self.write_count = 0

        def write(self, _snapshot) -> None:
            self.write_count += 1
            raise OSError("overlay unavailable")

        def close(self) -> None:
            pass

    channel = FailingChannel()
    shared = SharedInterviewState(
        channel,
        overlay_min_interval=0.001,
        heartbeat_interval=0.01,
    )
    try:
        # Construction performs one best-effort write. Waking the publisher
        # repeatedly must not turn the persistent failure into a busy loop.
        shared.apply_event({"kind": "transcript_partial", "text": "测试问题"})
        for _ in range(5):
            shared._publisher_wake.set()
        time.sleep(0.06)
        assert channel.write_count == 1
        assert shared._next_overlay_retry_at > shared._last_overlay_attempt
    finally:
        shared.close()


def test_overlay_snapshot_limits_history_without_truncating_main_state() -> None:
    class CapturingChannel:
        def __init__(self) -> None:
            self.snapshots = []

        def write(self, snapshot) -> None:
            self.snapshots.append(snapshot)

        def close(self) -> None:
            pass

    channel = CapturingChannel()
    shared = SharedInterviewState(channel)
    history = [
        {"id": index, "question": f"问题{index}", "answer": "答案"}
        for index in range(75, 0, -1)
    ]
    try:
        shared.publish(history=history)
        assert len(shared.snapshot()["history"]) == 75
        assert len(channel.snapshots[-1]["history"]) == 40
        assert channel.snapshots[-1]["history"][0]["id"] == 75
    finally:
        shared.close()
