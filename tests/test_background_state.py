from __future__ import annotations

import copy
import logging
import threading
import time

import pytest

from interview_assistant.bailian import BailianRealtimeAudioService
from interview_assistant.shared_state import SharedInterviewState


class RecordingOverlayChannel:
    def __init__(self) -> None:
        self.snapshots: list[dict] = []
        self.closed = False

    def write(self, snapshot: dict) -> None:
        self.snapshots.append(copy.deepcopy(snapshot))

    def close(self) -> None:
        self.closed = True


class FakeListener:
    def __init__(self) -> None:
        self.running = True
        self.stopped = False
        self.sink = None
        self.manual_questions: list[str] = []

    def set_event_sink(self, event_sink) -> None:
        self.sink = event_sink

    def emit(self, kind: str, **values) -> None:
        assert self.sink is not None
        self.sink({"kind": kind, "time": "12:34:56", **values})

    def stop(self) -> None:
        self.running = False
        self.stopped = True

    def start(self) -> None:
        self.running = True

    def submit_manual_question(self, question: str) -> str:
        self.manual_questions.append(question)
        return f"manual-turn-{len(self.manual_questions)}"


class BlockingStopListener(FakeListener):
    def __init__(self) -> None:
        super().__init__()
        self.stop_started = threading.Event()
        self.allow_stop = threading.Event()
        self.stop_calls = 0
        self.stop_lock = threading.Lock()

    def stop(self) -> None:
        with self.stop_lock:
            self.stop_calls += 1
            stop_call = self.stop_calls
        if stop_call == 1:
            self.stop_started.set()
            assert self.allow_stop.wait(timeout=1)
        super().stop()


class BlockingManualSubmissionListener(FakeListener):
    def __init__(self) -> None:
        super().__init__()
        self.submit_started = threading.Event()
        self.allow_submit = threading.Event()

    def submit_manual_question(self, question: str) -> str:
        self.submit_started.set()
        assert self.allow_submit.wait(timeout=1)
        return super().submit_manual_question(question)


def test_attached_listener_updates_shared_state_without_ui_drain() -> None:
    overlay = RecordingOverlayChannel()
    shared = SharedInterviewState(
        overlay_channel=overlay,
        overlay_min_interval=0.005,
        heartbeat_interval=0.03,
    )
    listener = FakeListener()
    seed = shared.snapshot()
    seed["history"] = [
        {"id": 4, "time": "旧", "question": "旧问题", "answer": "旧答案", "sources": []}
    ]
    seed["answer_sequence"] = 1
    shared.attach_listener(listener, seed=seed)

    listener.emit("answer_start", question="新问题", corrections=[])
    listener.emit("answer_delta", question="新问题", delta="第一段")
    listener.emit("answer_delta", question="新问题", delta="第二段")
    listener.emit("answer", question="新问题", text="第一段第二段", sources=["简历.md"])

    snapshot = shared.snapshot()
    assert snapshot["answer_sequence"] == 5
    assert snapshot["history"][0] == {
        "id": 5,
        "time": "12:34:56",
        "question": "新问题",
        "answer": "第一段第二段",
        "sources": ["简历.md"],
        "corrections": [],
        "origin": "asr",
    }
    assert snapshot["draft_question"] == ""
    assert snapshot["draft_answer"] == ""
    shared.close()


def test_overlay_heartbeat_continues_without_browser_activity() -> None:
    overlay = RecordingOverlayChannel()
    shared = SharedInterviewState(
        overlay_channel=overlay,
        overlay_min_interval=0.005,
        heartbeat_interval=0.02,
    )
    listener = FakeListener()
    shared.attach_listener(listener)

    deadline = time.monotonic() + 1
    while time.monotonic() < deadline and len(overlay.snapshots) < 4:
        time.sleep(0.005)

    assert len(overlay.snapshots) >= 4
    timestamps = [item["updated_at"] for item in overlay.snapshots[-3:]]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)
    shared.close()


def test_replaced_listener_cannot_overwrite_new_session() -> None:
    shared = SharedInterviewState()
    old = FakeListener()
    new = FakeListener()
    shared.attach_listener(old)
    stale_sink = old.sink
    shared.attach_listener(new)
    assert old.stopped is True

    assert stale_sink is not None
    stale_sink({"kind": "status", "message": "旧服务已停止", "time": "12:00:00"})
    new.emit("answer_start", question="新会话的问题")

    snapshot = shared.snapshot()
    assert snapshot["listener_status"] == "正在启动"
    assert snapshot["draft_question"] == "新会话的问题"


def test_restarting_listener_does_not_import_stale_browser_history() -> None:
    shared = SharedInterviewState()
    old = FakeListener()
    shared.attach_listener(old)
    old.emit("answer", question="后台新问题", text="后台新答案")
    old.running = False

    stale_seed = shared._empty_snapshot()
    stale_seed["history"] = [
        {"id": 1, "question": "网页旧问题", "answer": "网页旧答案", "sources": []}
    ]
    stale_seed["answer_sequence"] = 1
    replacement = FakeListener()
    shared.attach_listener(replacement, seed=stale_seed)

    snapshot = shared.snapshot()
    assert [item["question"] for item in snapshot["history"]] == ["后台新问题"]
    assert snapshot["answer_sequence"] == 1


def test_stopping_old_listener_cannot_overwrite_replacement_status() -> None:
    shared = SharedInterviewState()
    old = BlockingStopListener()
    shared.attach_listener(old)

    stopper = threading.Thread(target=shared.stop_listener)
    stopper.start()
    assert old.stop_started.wait(timeout=1)

    replacement = FakeListener()
    shared.attach_listener(replacement, status="新监听正在启动")
    old.allow_stop.set()
    stopper.join(timeout=1)

    assert not stopper.is_alive()
    assert shared.snapshot()["listener_status"] == "新监听正在启动"


def test_replaced_listener_cannot_be_started_as_invisible_orphan() -> None:
    class StartAwareListener(FakeListener):
        def __init__(self) -> None:
            super().__init__()
            self.running = False
            self.start_calls = 0

        def start(self) -> None:
            self.start_calls += 1
            self.running = True

    shared = SharedInterviewState()
    superseded = StartAwareListener()
    current = StartAwareListener()
    first_attached = threading.Event()
    allow_first_start = threading.Event()
    first_start_result: list[bool] = []

    def attach_then_start_first() -> None:
        shared.attach_listener(superseded)
        first_attached.set()
        assert allow_first_start.wait(timeout=1)
        first_start_result.append(shared.start_attached_listener(superseded))

    first_controller = threading.Thread(target=attach_then_start_first)
    first_controller.start()
    assert first_attached.wait(timeout=1)
    shared.attach_listener(current)
    allow_first_start.set()
    first_controller.join(timeout=1)

    assert not first_controller.is_alive()
    assert first_start_result == [False]
    assert superseded.start_calls == 0
    assert shared.start_attached_listener(current) is True
    assert current.start_calls == 1


def test_failed_listener_start_releases_current_slot() -> None:
    class FailingStartListener(FakeListener):
        def start(self) -> None:
            raise RuntimeError("thread start failed")

    shared = SharedInterviewState()
    listener = FailingStartListener()
    shared.attach_listener(listener)

    try:
        shared.start_attached_listener(listener)
    except RuntimeError as exc:
        assert str(exc) == "thread start failed"
    else:
        raise AssertionError("start failure should propagate to the controller")

    assert shared.listener is None
    assert listener.stopped is True
    assert callable(listener.sink)
    assert shared.snapshot()["listener_status"] == "监听启动失败"


def test_manual_question_routes_only_to_the_current_started_listener() -> None:
    shared = SharedInterviewState()
    first = FakeListener()
    first.running = False
    shared.attach_listener(first)

    with pytest.raises(RuntimeError, match="监听未运行或正在停止"):
        shared.submit_manual_question("尚未启动")

    assert shared.start_attached_listener(first) is True
    assert shared.submit_manual_question("  第一题  ") == "manual-turn-1"
    assert first.manual_questions == ["第一题"]

    replacement = FakeListener()
    replacement.running = False
    shared.attach_listener(replacement)

    with pytest.raises(RuntimeError, match="监听未运行或正在停止"):
        shared.submit_manual_question("替换期间不能误投")

    assert shared.start_attached_listener(replacement) is True
    assert shared.submit_manual_question("第二题") == "manual-turn-1"
    assert first.manual_questions == ["第一题"]
    assert replacement.manual_questions == ["第二题"]


def test_listener_replacement_cannot_interleave_with_manual_queue_insertion() -> None:
    shared = SharedInterviewState()
    old = BlockingManualSubmissionListener()
    old.running = False
    shared.attach_listener(old)
    assert shared.start_attached_listener(old) is True

    submitted: list[str] = []
    submitter = threading.Thread(
        target=lambda: submitted.append(shared.submit_manual_question("竞态问题"))
    )
    submitter.start()
    assert old.submit_started.wait(timeout=1)

    replacement = FakeListener()
    replacement.running = False
    replacement_started = threading.Event()
    replacement_attached = threading.Event()

    def replace_listener() -> None:
        replacement_started.set()
        shared.attach_listener(replacement)
        replacement_attached.set()

    replacer = threading.Thread(target=replace_listener)
    replacer.start()
    assert replacement_started.wait(timeout=1)
    assert replacement_attached.wait(timeout=0.05) is False

    old.allow_submit.set()
    submitter.join(timeout=1)
    replacer.join(timeout=1)

    assert not submitter.is_alive()
    assert not replacer.is_alive()
    assert submitted == ["manual-turn-1"]
    assert old.manual_questions == ["竞态问题"]
    assert replacement.manual_questions == []
    assert shared.listener is replacement

    with pytest.raises(RuntimeError, match="监听未运行或正在停止"):
        shared.submit_manual_question("不能投给尚未启动的新监听器")


def test_stop_closes_manual_question_ingress_before_listener_stop_finishes() -> None:
    shared = SharedInterviewState()
    listener = BlockingStopListener()
    listener.running = False
    shared.attach_listener(listener)
    assert shared.start_attached_listener(listener) is True

    stopper = threading.Thread(target=shared.stop_listener)
    stopper.start()
    assert listener.stop_started.wait(timeout=1)

    try:
        with pytest.raises(RuntimeError, match="监听未运行或正在停止"):
            shared.submit_manual_question("停止过程中的问题")
        assert listener.manual_questions == []
    finally:
        listener.allow_stop.set()
        stopper.join(timeout=1)

    assert not stopper.is_alive()


def test_manual_question_rejects_blank_input_without_touching_listener() -> None:
    shared = SharedInterviewState()
    listener = FakeListener()
    listener.running = False
    shared.attach_listener(listener)
    assert shared.start_attached_listener(listener) is True

    with pytest.raises(ValueError, match="请输入手动问题"):
        shared.submit_manual_question("  \n\t  ")

    assert listener.manual_questions == []


def test_overlay_failure_never_breaks_state_updates_or_publisher() -> None:
    class BrokenOverlay:
        def write(self, _snapshot: dict) -> None:
            raise TypeError("not JSON serializable")

        def close(self) -> None:
            pass

    # Constructor writes the initial snapshot, so use a channel which fails
    # only after initialisation to exercise both direct and background writes.
    class FailsAfterFirstWrite(BrokenOverlay):
        def __init__(self) -> None:
            self.calls = 0

        def write(self, _snapshot: dict) -> None:
            self.calls += 1
            if self.calls > 1:
                super().write(_snapshot)

    overlay = FailsAfterFirstWrite()
    shared = SharedInterviewState(
        overlay_channel=overlay,
        overlay_min_interval=0.001,
        heartbeat_interval=0.01,
    )
    shared.publish(listener_status="仍可运行")
    listener = FakeListener()
    shared.attach_listener(listener)
    listener.emit("answer", question="问题", text="答案")
    time.sleep(0.03)

    assert shared.snapshot()["history"][0]["answer"] == "答案"
    assert shared._publisher_thread is not None
    assert shared._publisher_thread.is_alive()
    shared.close()


def test_overlay_failure_logs_once_until_a_successful_recovery(caplog) -> None:
    class FlakyOverlay:
        def __init__(self) -> None:
            self.failing = False

        def write(self, _snapshot: dict) -> None:
            if self.failing:
                raise OSError("mapping unavailable")

        def close(self) -> None:
            pass

    overlay = FlakyOverlay()
    shared = SharedInterviewState(overlay_channel=overlay)
    caplog.set_level(logging.WARNING, logger="interview_assistant.shared_state")

    overlay.failing = True
    shared.publish(listener_status="第一次失败")
    shared.publish(listener_status="同一故障周期")
    overlay.failing = False
    shared.publish(listener_status="已恢复")
    overlay.failing = True
    shared.publish(listener_status="第二次失败")

    messages = [
        record.message for record in caplog.records
        if "overlay state publishing failed" in record.message
    ]
    assert len(messages) == 2
    shared.close()


def test_answer_failure_preserves_streamed_partial_without_fake_listener_error() -> None:
    shared = SharedInterviewState()
    listener = FakeListener()
    shared.attach_listener(listener)
    listener.emit("answer_start", question="为什么不用 set？", corrections=[])
    listener.emit("answer_delta", question="为什么不用 set？", delta="因为 set 会去重，")
    listener.emit(
        "answer_failed",
        question="为什么不用 set？",
        partial="因为 set 会去重，无法统计频次。",
        message="网络连接中断",
    )

    snapshot = shared.snapshot()
    assert snapshot["draft_question"] == ""
    assert snapshot["history"][0]["question"] == "为什么不用 set？"
    assert snapshot["history"][0]["answer"] == "因为 set 会去重，无法统计频次。"
    assert snapshot["history"][0]["failed"] is True
    assert snapshot["history"][0]["failure_message"] == "网络连接中断"
    assert "答案生成失败" in snapshot["listener_status"]
    assert snapshot["history"][0]["question"] != "监听错误"


def test_listener_error_during_generation_does_not_erase_inflight_draft() -> None:
    shared = SharedInterviewState()
    listener = FakeListener()
    shared.attach_listener(listener)
    listener.emit("answer_start", question="问题")
    listener.emit("answer_delta", delta="半段答案")
    listener.emit("error", message="DeepSeekError: timeout")

    snapshot = shared.snapshot()
    item = snapshot["history"][0]
    assert snapshot["draft_question"] == "问题"
    assert snapshot["draft_answer"] == "半段答案"
    assert item["listener_error"] is True
    assert item["question"] == "监听错误"
    assert "timeout" in item["answer"]


def test_bailian_service_delivers_directly_to_sink() -> None:
    received: list[dict] = []
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="",
        is_loopback=False,
        answer=lambda *_args, **_kwargs: ("", []),
        event_sink=received.append,
    )

    service._emit("answer_delta", question="问题", delta="答案")

    assert received[0]["delta"] == "答案"
    assert service.drain() == []
