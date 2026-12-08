import base64
import json
import queue
import threading
import time

import httpx
import pytest
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed

from interview_assistant.bailian import (
    BAILIAN_REALTIME_MODEL,
    BailianRealtimeAudioService,
    build_audio_append,
    build_realtime_url,
    build_session_finish,
    build_session_update,
    is_fatal_connection_error,
    parse_realtime_event,
)
from interview_assistant.browser_audio import BrowserAudioBridge
from interview_assistant.deepseek import DeepSeekError


def test_session_update_matches_qwen3_realtime_pcm_protocol() -> None:
    payload = build_session_update(language="zh", corpus="BM25 LangGraph")

    assert payload["type"] == "session.update"
    assert payload["session"]["input_audio_format"] == "pcm"
    assert payload["session"]["sample_rate"] == 16_000
    assert payload["session"]["input_audio_transcription"] == {
        "language": "zh",
        "corpus": {"text": "BM25 LangGraph"},
    }
    assert payload["session"]["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.2,
        "silence_duration_ms": 600,
    }


def test_realtime_url_uses_editable_model_and_preserves_query() -> None:
    url = build_realtime_url(
        "wss://example.com/realtime?region=cn&model=old",
        BAILIAN_REALTIME_MODEL,
    )

    assert url == (
        "wss://example.com/realtime?region=cn&model=qwen3-asr-flash-realtime"
    )


def test_audio_append_and_session_finish_match_realtime_events() -> None:
    pcm = b"\x01\x00\x02\x00"
    append = build_audio_append(pcm)

    assert append["type"] == "input_audio_buffer.append"
    assert base64.b64decode(append["audio"]) == pcm
    assert build_session_finish()["type"] == "session.finish"


def test_realtime_events_distinguish_partial_and_final_transcript() -> None:
    partial = parse_realtime_event(
        {
            "type": "conversation.item.input_audio_transcription.text",
            "text": "项目的技术",
            "stash": "架构",
        }
    )
    final = parse_realtime_event(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "项目的技术架构是什么",
        }
    )

    assert (partial.kind, partial.text) == ("partial", "项目的技术架构")
    assert (final.kind, final.text) == ("final", "项目的技术架构是什么")


def test_realtime_task_failure_keeps_provider_message() -> None:
    event = parse_realtime_event(
        {"type": "error", "error": {"message": "InvalidApiKey"}}
    )

    assert event.kind == "error"
    assert event.text == "InvalidApiKey"


def test_single_segment_transcription_failure_does_not_kill_session() -> None:
    event = parse_realtime_event(
        {
            "type": "conversation.item.input_audio_transcription.failed",
            "error": {"message": "audio too short"},
        }
    )

    assert event.kind == "transcription_failed"
    assert event.text == "audio too short"


@pytest.mark.parametrize(
    "message",
    [
        "InvalidApiKey",
        "server rejected WebSocket connection: HTTP 401",
        "server rejected WebSocket connection: HTTP 404",
        "model_not_found",
    ],
)
def test_configuration_errors_are_not_reconnected_forever(message: str) -> None:
    assert is_fatal_connection_error(message) is True


def test_transient_provider_errors_remain_reconnectable() -> None:
    assert is_fatal_connection_error("HTTP 429 too many requests") is False
    assert is_fatal_connection_error("HTTP 503 service unavailable") is False


def test_bailian_question_worker_emits_streaming_answer_events() -> None:
    def answer(question, on_delta=None):
        assert question == "项目技术架构是什么？"
        on_delta("分层")
        on_delta("架构")
        return "分层架构", ["resume.md"]

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
    )
    service._question_queue.put(("项目技术架构是什么？", []))
    service._question_queue.put(None)
    service._process_questions()

    events = service.drain()
    kinds = [event["kind"] for event in events]
    assert "transcript" in kinds
    assert "answer_start" in kinds
    assert [event["delta"] for event in events if event["kind"] == "answer_delta"] == ["分层", "架构"]
    assert next(event for event in events if event["kind"] == "answer")["text"] == "分层架构"


def test_manual_question_shares_fifo_and_bypasses_asr_filters() -> None:
    answered: list[str] = []
    validated: list[str] = []

    def validate(question: str) -> bool:
        validated.append(question)
        return True

    def answer(question, on_delta=None):
        answered.append(question)
        return f"回答：{question}", []

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
        question_validator=validate,
    )
    # start() normally opens this ingress gate and owns a live worker. Keep the
    # unit test independent from the realtime WebSocket while exercising the
    # same public submit preconditions.
    service._accepting_manual_questions = True
    service._processing_thread = threading.current_thread()
    service._queue_complete_question("同一道面试问题？")
    manual_turn_id = service.submit_manual_question("  同一道面试问题？  ")
    service._question_queue.put(None)

    service._process_questions()

    assert answered == ["同一道面试问题？", "同一道面试问题？"]
    assert validated == ["同一道面试问题？"]
    events = service.drain()
    answer_events = [event for event in events if event["kind"] == "answer"]
    assert [event["origin"] for event in answer_events] == ["asr", "manual"]
    assert answer_events[1]["turn_id"] == manual_turn_id
    assert [
        event["origin"] for event in events if event["kind"] == "transcript"
    ] == ["asr"]


def test_manual_question_rejects_blank_or_stopping_service_without_enqueueing(
) -> None:
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: ("答案", []),
    )
    service._accepting_manual_questions = True

    with pytest.raises(ValueError, match="请输入手动问题"):
        service.submit_manual_question("  \n")
    assert service._question_queue.qsize() == 0

    service.stop()
    with pytest.raises(RuntimeError, match="未运行|正在停止"):
        service.submit_manual_question("停止后不应入队")
    assert service._question_queue.qsize() == 0


def test_manual_question_flushes_pending_asr_final_before_itself() -> None:
    answered: list[str] = []
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: (
            answered.append(question) or "答案",
            [],
        ),
    )
    service._accepting_manual_questions = True
    service._processing_thread = threading.current_thread()
    pending = "你这个项目主要是"
    service._question_buffer.add_final(pending)
    # Simulate speech continuing so the buffer cannot commit on its timer.
    assert service._question_buffer.note_speech_started() is True

    service.submit_manual_question("手动插入的问题")

    assert service._question_buffer.pending_text == ""
    service._question_queue.put(None)
    service._process_questions()

    assert answered == [pending, "手动插入的问题"]


def test_manual_question_does_not_promote_asr_partial_without_a_final() -> None:
    answered: list[str] = []
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: (
            answered.append(question) or "答案",
            [],
        ),
    )
    service._accepting_manual_questions = True
    service._processing_thread = threading.current_thread()

    assert (
        service._question_buffer.preview_with_partial("尚未完成的语音")
        == "尚未完成的语音"
    )
    assert service._question_buffer.pending_text == ""
    service.submit_manual_question("手动问题")
    service._question_queue.put(None)
    service._process_questions()

    assert answered == ["手动问题"]


def test_interrupted_stream_recovers_silently_without_duplicate_deltas() -> None:
    calls: list[bool] = []

    def answer(question, on_delta=None):
        calls.append(on_delta is not None)
        if on_delta is not None:
            on_delta("已有半段")
            raise DeepSeekError("stream reset")
        return "完整答案", []

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
    )
    service._question_queue.put(("为什么？", []))
    service._question_queue.put(None)
    service._process_questions()

    events = service.drain()
    assert calls == [True, False]
    assert [event["delta"] for event in events if event["kind"] == "answer_delta"] == ["已有半段"]
    answers = [event for event in events if event["kind"] == "answer"]
    assert len(answers) == 1
    assert answers[0]["text"] == "完整答案"
    assert not [event for event in events if event["kind"] == "answer_failed"]


def test_failed_silent_recovery_preserves_streamed_partial_and_keeps_worker_alive() -> None:
    calls = 0

    def answer(question, on_delta=None):
        nonlocal calls
        calls += 1
        if on_delta is not None:
            on_delta("仍可使用的半段")
        raise DeepSeekError("offline")

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
    )
    service._question_queue.put(("为什么？", []))
    service._question_queue.put(None)
    service._process_questions()

    events = service.drain()
    failed = next(event for event in events if event["kind"] == "answer_failed")
    assert calls == 2
    assert failed["partial"] == "仍可使用的半段"
    assert events[-1]["kind"] == "status"
    assert "继续监听" in events[-1]["message"]


def test_connection_loss_discards_pending_half_question() -> None:
    committed: list[str] = []
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: ("答案", []),
    )
    service._question_buffer._on_commit = committed.append
    service._question_buffer.start()
    connection = object()
    service._connection = connection
    service._question_buffer.add_final("请介绍一下你使用的")

    service._mark_connection_lost(connection, "network reset")
    time.sleep(0.05)
    service._question_buffer.close(flush=True)

    assert committed == []
    assert service._question_buffer.pending_text == ""


def test_empty_final_resumes_pending_question_after_speech_restart() -> None:
    committed: list[str] = []
    arrived = threading.Event()
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: ("答案", []),
    )

    def commit(text: str) -> None:
        committed.append(text)
        arrived.set()

    service._question_buffer._on_commit = commit
    service._question_buffer._incomplete_delay = 0.03
    service._question_buffer.start()
    try:
        service._question_buffer.add_final("你这个项目主要是")
        assert service._question_buffer.note_speech_started() is True
        service._receive_events(
            [
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "transcript": "",
                    }
                )
            ]
        )
        assert arrived.wait(timeout=0.3)
        assert committed == ["你这个项目主要是"]
    finally:
        service._question_buffer.close(flush=False)


def test_pcm_queue_is_bounded_and_keeps_recent_audio() -> None:
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: ("答案", []),
    )
    for index in range(100):
        service.push_pcm16(index.to_bytes(2, "little"))

    queued = list(service._audio_queue.queue)
    assert service._audio_queue.qsize() == 64
    assert queued[-1][1] == (99).to_bytes(2, "little")


def test_browser_audio_health_only_emits_on_state_transitions() -> None:
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="",
        is_loopback=False,
        answer=lambda question, on_delta=None: ("答案", []),
        browser_bridge=object(),
        browser_token="token",
    )
    service._browser_capture_connected()
    service._ready.set()
    service.push_pcm16(b"\x01\x00")
    service.push_pcm16(b"\x02\x00")

    events = service.drain()
    assert sum("音频传输正常" in event.get("message", "") for event in events) == 1

    service._browser_last_pcm_at = time.monotonic() - 4
    service._check_browser_audio_health()
    service._check_browser_audio_health()
    stalled_events = service.drain()
    assert sum("没有音频数据" in event.get("message", "") for event in stalled_events) == 1

    service.push_pcm16(b"\x03\x00")
    assert any("音频传输正常" in event.get("message", "") for event in service.drain())


def test_stop_skips_questions_that_were_waiting_behind_current_answer() -> None:
    answered: list[str] = []
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: (answered.append(question) or "答案", []),
    )
    service._question_queue.put(("积压问题一", []))
    service._question_queue.put(("积压问题二", []))
    service._question_queue.put(None)
    service._stop.set()

    service._process_questions()

    assert answered == []


def test_waiting_asr_questions_are_replaced_by_latest_prompt() -> None:
    answered: list[str] = []
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: (answered.append(question) or "答案", []),
    )

    for index in range(50):
        service._queue_complete_question(f"第 {index} 道题是什么？")

    assert service._question_queue.maxsize > 0
    assert service._question_queue.qsize() == 1
    service._question_queue.put(None)
    service._process_questions()

    assert answered == ["第 49 道题是什么？"]


def test_new_question_stops_old_stream_publication_and_skips_old_final() -> None:
    old_started = threading.Event()
    release_old = threading.Event()
    calls: list[str] = []

    def answer(question, on_delta=None, *, turn_id="", revision=1):
        calls.append(question)
        if "旧问题" in question:
            on_delta("旧答案首段")
            old_started.set()
            assert release_old.wait(timeout=2)
            on_delta("这段已过期")
            return "旧答案完整版", []
        on_delta("新答案")
        return "新答案", []

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
    )
    service._queue_complete_question("旧问题是什么？")
    worker = threading.Thread(target=service._process_questions)
    worker.start()
    assert old_started.wait(timeout=1)

    service._queue_complete_question("新问题怎么解决？")
    service._question_queue.put(None)
    release_old.set()
    worker.join(timeout=3)
    assert not worker.is_alive()

    events = service.drain()
    assert calls == ["旧问题是什么？", "新问题怎么解决？"]
    deltas = [event["delta"] for event in events if event["kind"] == "answer_delta"]
    assert deltas == ["旧答案首段", "新答案"]
    answers = [event for event in events if event["kind"] == "answer"]
    assert [event["question"] for event in answers] == ["新问题怎么解决？"]


def test_spoken_correction_replaces_waiting_prompt_instead_of_appending() -> None:
    answered: list[tuple[str, int]] = []

    def answer(question, on_delta=None, *, turn_id="", revision=1):
        answered.append((question, revision))
        return "答案", []

    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=answer,
    )
    service._queue_complete_question("Redis 怎么保证一致性？")
    service._queue_complete_question("不是 Redis，我说的是 Kafka")
    service._question_queue.put(None)
    service._process_questions()

    assert answered == [("Kafka 怎么保证一致性？", 2)]


def test_duplicate_asr_result_is_removed_before_answer_backlog() -> None:
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="test-device",
        is_loopback=True,
        answer=lambda question, on_delta=None: ("答案", []),
    )

    service._queue_complete_question("介绍一下 LangGraph 的工作原理")
    service._queue_complete_question("介绍一下 LangGraph 的工作原理。")

    assert service._question_queue.qsize() == 1
    assert any(event["kind"] == "status" and "重复" in event["message"] for event in service.drain())


def test_browser_capture_bridge_serves_page_and_forwards_pcm() -> None:
    bridge = BrowserAudioBridge()
    received: list[bytes] = []
    arrived = threading.Event()
    token = bridge.new_token()

    def receive_pcm(data: bytes) -> None:
        received.append(data)
        arrived.set()

    bridge.register(token, receive_pcm)
    try:
        with httpx.Client(trust_env=False, timeout=3) as client:
            page = client.get(bridge.capture_url(token))
        assert page.status_code == 200
        assert "getDisplayMedia" in page.text
        assert "sampleRate: 16000" in page.text
        assert "scheduleBridgeReconnect" in page.text
        assert "[1000, 1001, 1008, 4001].includes(event.code)" in page.text

        with connect(f"ws://127.0.0.1:{bridge.port}/stream?token={token}", proxy=None) as socket:
            socket.send(b"\x01\x00\x02\x00")
            assert arrived.wait(timeout=2)
        assert received == [b"\x01\x00\x02\x00"]
    finally:
        bridge.unregister(token)
        bridge.close()


def test_browser_capture_bridge_forwards_microphone_control_messages() -> None:
    bridge = BrowserAudioBridge()
    controls: list[dict] = []
    arrived = threading.Event()
    token = bridge.new_token()

    def receive_control(payload: dict) -> None:
        controls.append(payload)
        arrived.set()

    bridge.register(token, lambda _pcm: None, on_control=receive_control)
    try:
        with connect(bridge.stream_url(token), proxy=None) as socket:
            socket.send(json.dumps({"action": "segment_start"}))
            assert arrived.wait(timeout=2)
        assert controls == [{"action": "segment_start"}]
    finally:
        bridge.unregister(token)
        bridge.close()


def test_microphone_segment_keeps_live_subtitles_but_waits_for_manual_end() -> None:
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="",
        is_loopback=False,
        answer=lambda question, on_delta=None: ("答案", []),
        capture_mode="microphone",
    )
    service._browser_capture_control({"action": "segment_start"})
    service._receive_events(
        [
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.text",
                    "text": "请介绍一下",
                    "stash": "这个项目",
                }
            ),
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "请介绍一下这个项目",
                }
            ),
        ]
    )

    assert service._question_queue.qsize() == 0
    partials = [
        event["text"]
        for event in service.drain()
        if event["kind"] == "transcript_partial" and event.get("text")
    ]
    assert partials[-1] == "请介绍一下这个项目"

    service._browser_capture_control({"action": "segment_end"})
    service._cancel_manual_commit()
    service._commit_manual_segment()

    queued = service._question_queue.get_nowait()
    assert queued.transcript == "请介绍一下这个项目"
    assert queued.revision == 1


def test_new_microphone_segment_commits_a_rapidly_ended_previous_question() -> None:
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="",
        is_loopback=False,
        answer=lambda question, on_delta=None: ("答案", []),
        capture_mode="microphone",
    )
    service._browser_capture_control({"action": "segment_start"})
    with service._manual_segment_lock:
        service._manual_preview_text = "上一道问题是什么"
    service._browser_capture_control({"action": "segment_end"})
    service._browser_capture_control({"action": "segment_start"})

    queued = service._question_queue.get_nowait()
    assert queued.transcript == "上一道问题是什么"
    service._cancel_manual_commit()


def test_duplicate_capture_page_is_replaced_without_duplicate_audio() -> None:
    bridge = BrowserAudioBridge()
    received: list[bytes] = []
    token = bridge.new_token()
    connected = 0
    disconnected = 0
    lifecycle_lock = threading.Lock()

    def on_connect() -> None:
        nonlocal connected
        with lifecycle_lock:
            connected += 1

    def on_disconnect() -> None:
        nonlocal disconnected
        with lifecycle_lock:
            disconnected += 1

    bridge.register(
        token,
        received.append,
        on_connect=on_connect,
        on_disconnect=on_disconnect,
    )
    first = connect(f"ws://127.0.0.1:{bridge.port}/stream?token={token}", proxy=None)
    second = None
    try:
        second = connect(f"ws://127.0.0.1:{bridge.port}/stream?token={token}", proxy=None)
        with pytest.raises(ConnectionClosed) as closed:
            first.recv(timeout=2)
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == 4001

        second.send(b"\x03\x00")
        deadline = time.monotonic() + 2
        while not received and time.monotonic() < deadline:
            time.sleep(0.01)
        assert received == [b"\x03\x00"]
        with lifecycle_lock:
            assert connected == 2
            # The replaced first connection must not announce that the active
            # second capture page disconnected.
            assert disconnected == 0
    finally:
        first.close()
        if second is not None:
            second.close()
        bridge.unregister(token)
        bridge.close()


def test_realtime_service_reconnects_after_transient_upstream_loss(monkeypatch) -> None:
    connections: list[object] = []

    class FakeBridge:
        def register(self, token, callback, **kwargs):
            self.callback = callback

        def unregister(self, token):
            pass

        def capture_url(self, token):
            return "http://127.0.0.1/capture"

    class FakeConnection:
        def __init__(self, number: int) -> None:
            self.number = number
            self.messages: queue.Queue[dict | Exception | None] = queue.Queue()
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            self.close()

        def send(self, raw: str) -> None:
            event_type = json.loads(raw)["type"]
            if event_type == "session.update":
                self.messages.put({"type": "session.updated"})
                if self.number == 1:
                    timer = threading.Timer(
                        0.12,
                        lambda: self.messages.put(ConnectionError("temporary reset")),
                    )
                    timer.daemon = True
                    timer.start()
            elif event_type == "session.finish":
                self.messages.put({"type": "session.finished"})

        def __iter__(self):
            while not self.closed:
                try:
                    item = self.messages.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                yield json.dumps(item)

        def close(self, *args):
            if not self.closed:
                self.closed = True
                self.messages.put(None)

    def fake_connect(*args, **kwargs):
        connection = FakeConnection(len(connections) + 1)
        connections.append(connection)
        return connection

    monkeypatch.setattr("interview_assistant.bailian.connect", fake_connect)
    service = BailianRealtimeAudioService(
        api_key="test-key",
        device_id="",
        is_loopback=False,
        answer=lambda question, on_delta=None: ("答案", []),
        browser_bridge=FakeBridge(),
        browser_token="token",
    )
    service.start()
    try:
        deadline = time.monotonic() + 3
        while len(connections) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(connections) >= 2
        deadline = time.monotonic() + 2
        while not service._ready.is_set() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert service._ready.is_set()
        assert service.running
        assert not [event for event in service.drain() if event["kind"] == "error"]
    finally:
        service.stop()
        if service._thread:
            service._thread.join(timeout=3)
    assert not service.running
