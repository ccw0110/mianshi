from __future__ import annotations

import base64
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from websockets.sync.client import connect

from .browser_audio import BrowserAudioBridge
from .deepseek import DeepSeekError
from .question_buffer import QuestionTurnBuffer, merge_transcript_parts
from .question_turns import (
    LateQuestionMerger,
    answer_accepts_turn_metadata,
    invoke_answer,
)
from .transcript_text import clean_transcript, correct_domain_terms


BAILIAN_REALTIME_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
BAILIAN_REALTIME_MODEL = "qwen3-asr-flash-realtime"
_AUDIO_QUEUE_CHUNKS = 64
_AUDIO_MAX_AGE_SECONDS = 3.0
_QUESTION_QUEUE_ITEMS = 16
_RECONNECT_DELAYS = (0.25, 0.5, 1.0, 2.0, 4.0, 5.0)

logger = logging.getLogger(__name__)


class _QuestionSuperseded(RuntimeError):
    """Abort an obsolete model stream without surfacing a user-facing error."""


@dataclass(frozen=True)
class RealtimeAsrEvent:
    kind: str
    text: str = ""


@dataclass(frozen=True)
class _QueuedQuestion:
    turn_id: str
    revision: int
    transcript: str
    corrections: tuple[tuple[str, str], ...] = ()
    origin: str = "asr"
    generation: int = 0
    intent: str = "question"
    supersedes_turn_id: str | None = None
    validated: bool = False

    @property
    def is_revision(self) -> bool:
        return self.revision > 1


class _ReplacingQuestionQueue(queue.Queue):
    """Bounded FIFO whose automatic backlog is coalesced to the latest job.

    Explicit typed questions keep their insertion order.  ASR questions are
    replaceable because answering an old prompt after the interviewer has
    already corrected or changed it is actively harmful in a live interview.
    """

    def __init__(self, maxsize: int = _QUESTION_QUEUE_ITEMS) -> None:
        super().__init__(maxsize=maxsize)

    def put_latest_asr(self, item: _QueuedQuestion) -> int:
        with self.not_full:
            removed = self._remove_waiting_asr_locked()
            if self.maxsize > 0 and self._qsize() >= self.maxsize:
                return -1
            self._put(item)
            self.unfinished_tasks += 1
            self.not_empty.notify()
            return removed

    def put_manual(self, item: _QueuedQuestion) -> int:
        with self.not_full:
            removed = 0
            if self.maxsize > 0 and self._qsize() >= self.maxsize:
                removed = self._remove_waiting_asr_locked()
            if self.maxsize > 0 and self._qsize() >= self.maxsize:
                raise queue.Full
            self._put(item)
            self.unfinished_tasks += 1
            self.not_empty.notify()
            return removed

    def discard_waiting_asr(self) -> int:
        with self.not_full:
            return self._remove_waiting_asr_locked()

    def _remove_waiting_asr_locked(self) -> int:
        retained = [
            queued
            for queued in self.queue
            if not (
                isinstance(queued, _QueuedQuestion)
                and queued.origin == "asr"
            )
        ]
        removed = len(self.queue) - len(retained)
        if not removed:
            return 0
        self.queue.clear()
        self.queue.extend(retained)
        self.unfinished_tasks = max(0, self.unfinished_tasks - removed)
        if self.unfinished_tasks == 0:
            self.all_tasks_done.notify_all()
        self.not_full.notify_all()
        return removed


def build_realtime_url(websocket_url: str, model: str) -> str:
    """Return a Realtime URL whose model query matches the editable model field."""
    url = websocket_url.strip()
    selected_model = model.strip()
    if not url:
        raise ValueError("请填写百炼 WebSocket URL")
    if not selected_model:
        raise ValueError("请填写百炼实时识别模型")
    parts = urlsplit(url)
    if parts.scheme not in {"ws", "wss"} or not parts.netloc:
        raise ValueError("百炼 WebSocket URL 必须以 ws:// 或 wss:// 开头")
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["model"] = selected_model
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def build_session_update(
    language: str | None = "zh",
    corpus: str = "",
    vad_threshold: float = 0.2,
    silence_duration_ms: int = 600,
) -> dict:
    transcription: dict = {}
    if language:
        transcription["language"] = language
    if corpus.strip():
        transcription["corpus"] = {"text": corpus.strip()}
    return {
        "event_id": f"event_{uuid4().hex}",
        "type": "session.update",
        "session": {
            "modalities": ["text"],
            "input_audio_format": "pcm",
            "sample_rate": 16_000,
            "input_audio_transcription": transcription,
            "turn_detection": {
                "type": "server_vad",
                "threshold": vad_threshold,
                "silence_duration_ms": silence_duration_ms,
            },
        },
    }


def build_audio_append(pcm: bytes) -> dict:
    return {
        "event_id": f"event_{uuid4().hex}",
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(pcm).decode("ascii"),
    }


def build_session_finish() -> dict:
    return {"event_id": f"event_{uuid4().hex}", "type": "session.finish"}


def parse_realtime_event(payload: dict) -> RealtimeAsrEvent:
    event_type = str(payload.get("type") or "")
    if event_type == "session.created":
        return RealtimeAsrEvent("created")
    if event_type == "session.updated":
        return RealtimeAsrEvent("ready")
    if event_type == "input_audio_buffer.speech_started":
        return RealtimeAsrEvent("speech_started")
    if event_type == "input_audio_buffer.speech_stopped":
        return RealtimeAsrEvent("speech_stopped")
    if event_type in {"error", "conversation.item.input_audio_transcription.failed"}:
        error = payload.get("error") or {}
        message = str(error.get("message") or payload.get("message") or "百炼实时转写失败")
        kind = "transcription_failed" if event_type.endswith("transcription.failed") else "error"
        return RealtimeAsrEvent(kind, message)
    if event_type == "session.finished":
        return RealtimeAsrEvent("closed")
    if event_type == "conversation.item.input_audio_transcription.text":
        text = f"{payload.get('text') or ''}{payload.get('stash') or ''}".strip()
        return RealtimeAsrEvent("partial", text) if text else RealtimeAsrEvent("ignore")
    if event_type == "conversation.item.input_audio_transcription.completed":
        return RealtimeAsrEvent("final", str(payload.get("transcript") or "").strip())
    return RealtimeAsrEvent("ignore")


def is_fatal_connection_error(message: str) -> bool:
    """Return whether reconnecting cannot fix a provider configuration error."""
    compact = "".join(message.lower().split())
    markers = (
        "invalidapikey",
        "invalid_api_key",
        "authenticationfail",
        "authenticationerror",
        "unauthorized",
        "forbidden",
        "permissiondenied",
        "modelnotfound",
        "model_not_found",
        "unsupportedmodel",
        "invalidparameter",
        "invalidurl",
        "statuscode:400",
        "statuscode:404",
        "statuscode:401",
        "statuscode:403",
        "http400",
        "http404",
        "http401",
        "http403",
    )
    return any(marker in compact for marker in markers)


def _near_duplicate_transcript(current: str, previous: str) -> bool:
    normalized = "".join(current.lower().split())
    old = "".join(previous.lower().split())
    if not normalized or not old:
        return False
    if normalized == old:
        return True
    shorter, longer = sorted((normalized, old), key=len)
    return bool(
        len(shorter) > 8
        and shorter in longer
        and len(shorter) / max(len(longer), 1) >= 0.7
    )


class BailianRealtimeAudioService:
    """Stream browser-captured PCM to Bailian and answer completed questions."""

    def __init__(
        self,
        api_key: str,
        device_id: str,
        is_loopback: bool,
        answer: Callable,
        hotwords: str = "",
        question_validator: Callable[[str], bool] | None = None,
        input_sample_rate: int = 48_000,
        websocket_url: str = BAILIAN_REALTIME_URL,
        model: str = BAILIAN_REALTIME_MODEL,
        language: str | None = "zh",
        vad_threshold: float = 0.2,
        silence_duration_ms: int = 600,
        browser_bridge: BrowserAudioBridge | None = None,
        browser_token: str = "",
        capture_mode: str = "system",
        event_sink: Callable[[dict], None] | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("请先填写百炼 API Key")
        self.api_key = api_key.strip()
        self.device_id = device_id
        self.is_loopback = is_loopback
        self.answer = answer
        self.hotwords = hotwords.strip()
        self.question_validator = question_validator
        self.input_sample_rate = input_sample_rate
        self.model = model.strip()
        self.websocket_url = build_realtime_url(websocket_url, self.model)
        self.language = language
        self.vad_threshold = vad_threshold
        self.silence_duration_ms = silence_duration_ms
        self.browser_bridge = browser_bridge
        self.browser_token = browser_token
        if capture_mode not in {"system", "microphone"}:
            raise ValueError("音频采集模式无效")
        self.capture_mode = capture_mode
        self._event_sink = event_sink
        self.events: queue.Queue[dict] = queue.Queue()
        self._question_queue: _ReplacingQuestionQueue = _ReplacingQuestionQueue()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._receiver_thread: threading.Thread | None = None
        self._processing_thread: threading.Thread | None = None
        self._sender_thread: threading.Thread | None = None
        self._connection = None
        self._startup_error = ""
        self._connection_error = ""
        self._fatal_connection_error = False
        self._connection_lost = threading.Event()
        self._connection_lock = threading.Lock()
        self._browser_capture_active = threading.Event()
        self._browser_audio_lock = threading.Lock()
        self._browser_connected_at = 0.0
        self._browser_last_pcm_at = 0.0
        self._browser_flow_state = "disconnected"
        self._manual_segment_lock = threading.RLock()
        self._manual_segment_active = False
        self._manual_segment_ending = False
        self._manual_final_text = ""
        self._manual_preview_text = ""
        self._manual_commit_timer: threading.Timer | None = None
        self._last_transcript = ""
        self._last_transcript_at = 0.0
        self._last_queued_transcript = ""
        self._last_queued_at = 0.0
        # Serialise ASR and typed-question dispatch into the one answer FIFO.
        # Queue.put is deliberately kept inside this lock so two producers
        # cannot calculate one order and insert in the opposite order.
        self._dedupe_lock = threading.RLock()
        self._accepting_manual_questions = False
        self._question_merger = LateQuestionMerger()
        self._turn_corrections: dict[str, tuple[tuple[str, str], ...]] = {}
        self._latest_asr_generation = 0
        self._presented_turn_ids: set[str] = set()
        self._answer_accepts_turn_metadata = answer_accepts_turn_metadata(answer)
        self._finishing = False
        self._send_lock = threading.Lock()
        self._audio_not_before = 0.0
        self._audio_queue: queue.Queue[tuple[float, bytes] | None] = queue.Queue(
            maxsize=_AUDIO_QUEUE_CHUNKS
        )
        self._question_buffer = QuestionTurnBuffer(
            self._queue_complete_question,
            prioritize_first_fragment=True,
        )

    @property
    def capture_url(self) -> str:
        if not self.browser_bridge or not self.browser_token:
            return ""
        return self.browser_bridge.capture_url(self.browser_token)

    @property
    def running(self) -> bool:
        return bool(
            (self._thread and self._thread.is_alive())
            or (self._processing_thread and self._processing_thread.is_alive())
        )

    def start(self) -> None:
        with self._dedupe_lock:
            if self.running:
                return
            self._stop.clear()
            self._ready.clear()
            self._connection_lost.clear()
            self._finishing = False
            self._accepting_manual_questions = True
            self._thread = threading.Thread(
                target=self._run,
                name="bailian-audio",
                daemon=True,
            )
            try:
                self._thread.start()
            except Exception:
                self._accepting_manual_questions = False
                self._stop.set()
                raise

    def stop(self) -> None:
        # The acceptance gate and stop flag change atomically relative to a
        # typed submit. stop() winning the lock means the submit is rejected.
        with self._dedupe_lock:
            self._accepting_manual_questions = False
            self._stop.set()
        self._connection_lost.set()

    def drain(self) -> list[dict]:
        drained: list[dict] = []
        while True:
            try:
                drained.append(self.events.get_nowait())
            except queue.Empty:
                return drained

    def set_event_sink(self, event_sink: Callable[[dict], None] | None) -> None:
        """Route future events to a process-owned sink instead of the UI queue."""
        self._event_sink = event_sink

    def submit_manual_question(self, question: str) -> str:
        """Append a typed question to the same FIFO used by ASR questions.

        Typed questions deliberately bypass ASR-only duplicate and prompt
        filters: submitting the same wording again is a valid way to regenerate
        an answer, and a user-entered correction must not be rejected as noise.
        """

        transcript = str(question or "").strip()
        if not transcript:
            raise ValueError("请输入手动问题")
        with self._dedupe_lock:
            if (
                not self._accepting_manual_questions
                or self._stop.is_set()
                or not self.running
            ):
                raise RuntimeError("监听未运行或正在停止，无法加入手动问题")
            # A typed question is an explicit conversational boundary. Commit
            # any ASR-final text which was already waiting out its short merge
            # delay first, so it cannot appear behind a later manual submit.
            # A provider partial alone is not stored in this buffer and is not
            # forced into a question by flush().
            self._question_buffer.flush()
            # Later ASR text must never revise the speech turn which preceded
            # this typed question.
            self._question_merger.break_sequence()
            self._last_queued_transcript = ""
            self._last_queued_at = 0.0
            turn_id = uuid4().hex
            try:
                self._question_queue.put_manual(
                    _QueuedQuestion(
                        turn_id=turn_id,
                        revision=1,
                        transcript=transcript,
                        origin="manual",
                    )
                )
            except queue.Full as exc:
                raise RuntimeError("待回答的手动问题过多，请稍后再试") from exc
        return turn_id

    def _emit(self, kind: str, **payload) -> None:
        event = {"kind": kind, "time": time.strftime("%H:%M:%S"), **payload}
        sink = self._event_sink
        if sink is None:
            self.events.put(event)
            return
        try:
            sink(event)
        except Exception:
            # Keep a fallback for callers still using drain(); never allow a
            # presentation-state failure to terminate realtime ASR.
            logger.exception("Bailian event sink failed; retaining event in fallback queue")
            self.events.put(event)

    def _run(self) -> None:
        self._emit("status", message="正在连接百炼实时语音识别…")
        if not self.browser_bridge or not self.browser_token:
            self._emit("error", message="云端版需要浏览器音频采集桥")
            self._emit("status", message="已停止")
            return
        self.browser_bridge.register(
            self.browser_token,
            self.push_pcm16,
            on_control=self._browser_capture_control,
            on_connect=self._browser_capture_connected,
            on_disconnect=self._browser_capture_disconnected,
        )
        self._processing_thread = threading.Thread(
            target=self._process_questions,
            name="bailian-answer-processing",
            daemon=True,
        )
        self._processing_thread.start()
        self._sender_thread = threading.Thread(
            target=self._send_audio,
            name="bailian-audio-sender",
            daemon=True,
        )
        self._sender_thread.start()
        self._question_buffer.start()
        reconnect_attempt = 0
        ever_ready = False
        try:
            while not self._stop.is_set():
                if reconnect_attempt:
                    delay = _RECONNECT_DELAYS[min(reconnect_attempt - 1, len(_RECONNECT_DELAYS) - 1)]
                    self._emit(
                        "status",
                        message=f"百炼连接中断，{delay:g} 秒后自动重连…",
                    )
                    if self._stop.wait(delay):
                        break

                self._ready.clear()
                self._connection_lost.clear()
                self._startup_error = ""
                self._connection_error = ""
                self._fatal_connection_error = False
                connection = None
                ready_at = 0.0
                try:
                    with connect(
                        self.websocket_url,
                        additional_headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "OpenAI-Beta": "realtime=v1",
                        },
                        compression=None,
                        open_timeout=15,
                        close_timeout=3,
                        ping_interval=15,
                        ping_timeout=10,
                        max_size=2 * 1024 * 1024,
                        # Match gu-mianshi's direct WebSocket connection. A
                        # system-wide SOCKS proxy without python-socks would
                        # otherwise break startup.
                        proxy=None,
                    ) as connection:
                        with self._connection_lock:
                            self._connection = connection
                        self._receiver_thread = threading.Thread(
                            target=self._receive_events,
                            args=(connection,),
                            name="bailian-asr-events",
                            daemon=True,
                        )
                        self._receiver_thread.start()
                        with self._send_lock:
                            connection.send(
                                json.dumps(
                                    build_session_update(
                                        language=self.language,
                                        corpus=self.hotwords,
                                        vad_threshold=self.vad_threshold,
                                        silence_duration_ms=self.silence_duration_ms,
                                    ),
                                    ensure_ascii=False,
                                )
                            )

                        deadline = time.monotonic() + 15
                        while (
                            not self._stop.is_set()
                            and not self._ready.is_set()
                            and not self._connection_lost.is_set()
                            and time.monotonic() < deadline
                        ):
                            self._connection_lost.wait(timeout=0.05)
                        if self._stop.is_set():
                            self._finish_task()
                            break
                        if not self._ready.is_set():
                            detail = self._connection_error or self._startup_error
                            if not detail:
                                detail = "连接百炼实时语音识别超时"
                            if self._fatal_connection_error or is_fatal_connection_error(detail):
                                raise PermissionError(detail)
                            raise ConnectionError(detail)

                        ready_at = time.monotonic()
                        if ever_ready:
                            if self.capture_mode == "microphone":
                                message = "百炼连接已恢复，麦克风模式可以继续收音"
                            else:
                                message = (
                                    "百炼连接已恢复，系统音频正在实时识别"
                                    if self._browser_capture_active.is_set()
                                    else "百炼连接已恢复，等待系统音频采集页接入"
                                )
                            self._emit("status", message=message)
                        else:
                            if self.capture_mode == "microphone":
                                message = "麦克风识别已就绪，正在等待收音"
                            else:
                                message = (
                                    "系统音频已接通，百炼正在实时识别"
                                    if self._browser_capture_active.is_set()
                                    else "请打开系统音频采集页并开始共享"
                                )
                            self._emit("status", message=message)
                        ever_ready = True

                        while (
                            not self._stop.is_set()
                            and not self._connection_lost.wait(timeout=0.1)
                        ):
                            self._check_browser_audio_health()
                        if self._stop.is_set():
                            self._finish_task()
                        elif self._fatal_connection_error:
                            raise PermissionError(
                                self._connection_error or "API Key、模型或权限配置无效"
                            )
                except PermissionError as exc:
                    detail = str(exc) or "API Key、模型或权限配置无效"
                    if connection is not None and not self._connection_lost.is_set():
                        self._mark_connection_lost(connection, detail, fatal=True)
                    logger.error("Bailian connection rejected: %s", detail)
                    self._emit("error", message=f"百炼实时语音连接失败：{detail}")
                    break
                except Exception as exc:
                    detail = self._connection_error or self._startup_error or f"{type(exc).__name__}: {exc}"
                    if connection is not None and not self._connection_lost.is_set():
                        self._mark_connection_lost(connection, detail)
                    logger.warning("Bailian realtime connection lost; retrying: %s", detail)
                    if is_fatal_connection_error(detail):
                        self._emit("error", message=f"百炼实时语音连接失败：{detail}")
                        break
                finally:
                    self._ready.clear()
                    with self._connection_lock:
                        if self._connection is connection:
                            self._connection = None
                    receiver = self._receiver_thread
                    if receiver and receiver is not threading.current_thread():
                        receiver.join(timeout=1)

                if self._stop.is_set():
                    break
                # A connection that survived normal interview traffic resets
                # backoff. Repeated immediate disconnects back off progressively.
                if ready_at and time.monotonic() - ready_at >= 10:
                    reconnect_attempt = 1
                else:
                    reconnect_attempt += 1
        finally:
            self._cancel_manual_commit()
            with self._dedupe_lock:
                self._accepting_manual_questions = False
                self._stop.set()
            self._connection_lost.set()
            if self.browser_bridge and self.browser_token:
                self.browser_bridge.unregister(self.browser_token)
            self._question_buffer.close(flush=False)
            try:
                self._question_queue.put_nowait(None)
            except queue.Full:
                # The worker checks the stop flag with a timed get, so a full
                # manual queue cannot deadlock shutdown waiting for a sentinel.
                pass
            try:
                self._audio_queue.put_nowait(None)
            except queue.Full:
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    pass
                self._audio_queue.put_nowait(None)
            with self._connection_lock:
                connection = self._connection
                self._connection = None
            if connection is not None:
                try:
                    connection.close()
                except Exception as exc:
                    logger.debug("Ignoring Bailian close failure: %s", exc)
            if self._receiver_thread:
                self._receiver_thread.join(timeout=1)
            if self._sender_thread:
                self._sender_thread.join(timeout=2)
            if self._processing_thread:
                self._processing_thread.join(timeout=65)
            self._emit("status", message="已停止")

    def _browser_capture_connected(self) -> None:
        self._browser_capture_active.set()
        with self._browser_audio_lock:
            self._browser_connected_at = time.monotonic()
            self._browser_last_pcm_at = 0.0
            self._browser_flow_state = (
                "idle" if self.capture_mode == "microphone" else "awaiting"
            )
        if not self._stop.is_set():
            message = (
                "麦克风已就绪，按空格或 ▶ 开始收音"
                if self.capture_mode == "microphone"
                else "系统音频采集页已连接，正在确认音频数据…"
            )
            self._emit("status", message=message)

    def _browser_capture_disconnected(self) -> None:
        self._browser_capture_active.clear()
        with self._browser_audio_lock:
            self._browser_flow_state = "disconnected"
        if not self._stop.is_set():
            message = (
                "麦克风连接已断开，再按一次 ▶ 可重新连接"
                if self.capture_mode == "microphone"
                else "系统音频采集已断开；若未自动恢复，请在采集页重新开始共享"
            )
            self._emit("status", message=message)

    def _note_browser_pcm(self) -> None:
        recovered = False
        with self._browser_audio_lock:
            if self._browser_flow_state in {"awaiting", "stalled"}:
                recovered = True
            self._browser_last_pcm_at = time.monotonic()
            self._browser_flow_state = "flowing"
        if recovered and not self._stop.is_set():
            if self.capture_mode == "microphone":
                message = (
                    "正在收音并实时识别，再按空格结束"
                    if self._ready.is_set()
                    else "正在收音，等待百炼连接"
                )
            else:
                message = (
                    "系统音频传输正常，百炼正在实时识别"
                    if self._ready.is_set()
                    else "系统音频传输正常，正在等待百炼连接"
                )
            self._emit("status", message=message)

    def _check_browser_audio_health(self) -> None:
        if self.capture_mode == "microphone":
            with self._manual_segment_lock:
                if not self._manual_segment_active:
                    return
        now = time.monotonic()
        notify = False
        with self._browser_audio_lock:
            if self._browser_flow_state == "awaiting":
                notify = now - self._browser_connected_at > 3
            elif self._browser_flow_state == "flowing":
                notify = now - self._browser_last_pcm_at > 3
            if notify:
                self._browser_flow_state = "stalled"
        if notify and not self._stop.is_set():
            self._emit(
                "status",
                message=(
                    "麦克风没有收到音频，请检查浏览器权限和输入设备"
                    if self.capture_mode == "microphone"
                    else "采集页已连接但没有音频数据，请检查共享是否仍在继续"
                ),
            )

    def _browser_capture_control(self, payload: dict) -> None:
        """Handle explicit microphone segment boundaries from the main page."""
        if self.capture_mode != "microphone" or self._stop.is_set():
            return
        action = str(payload.get("action") or "")
        if action == "segment_start":
            self._cancel_manual_commit()
            # A very fast next question may begin before the 1.2 s fallback
            # timer for the previous button press fires. Commit that completed
            # segment now instead of silently clearing it.
            with self._manual_segment_lock:
                previous_is_ending = self._manual_segment_ending
            if previous_is_ending:
                self._commit_manual_segment()
            with self._manual_segment_lock:
                self._manual_segment_active = True
                self._manual_segment_ending = False
                self._manual_final_text = ""
                self._manual_preview_text = ""
            with self._browser_audio_lock:
                self._browser_connected_at = time.monotonic()
                self._browser_last_pcm_at = 0.0
                self._browser_flow_state = "awaiting"
            self._emit("transcript_partial", text="")
            self._emit("status", message="正在收音并实时识别，再按空格结束")
            return
        if action == "segment_end":
            with self._manual_segment_lock:
                if not self._manual_segment_active:
                    return
                self._manual_segment_active = False
                self._manual_segment_ending = True
            with self._browser_audio_lock:
                self._browser_flow_state = "idle"
            self._emit("status", message="收音已结束，正在确认最终字幕…")
            # The browser appends a short silence tail before this control
            # message. Give server VAD time to return its last final event;
            # fall back to the most recent partial if the provider is slow.
            self._schedule_manual_commit(1.2)
            return
        if action == "capture_error":
            detail = str(payload.get("message") or "浏览器无法使用麦克风")
            with self._manual_segment_lock:
                self._manual_segment_active = False
                self._manual_segment_ending = False
            with self._browser_audio_lock:
                self._browser_flow_state = "idle"
            self._emit("status", message=f"麦克风启动失败：{detail}")

    def _cancel_manual_commit(self) -> None:
        with self._manual_segment_lock:
            timer = self._manual_commit_timer
            self._manual_commit_timer = None
        if timer is not None:
            timer.cancel()

    def _schedule_manual_commit(self, delay: float) -> None:
        with self._manual_segment_lock:
            previous = self._manual_commit_timer
            timer = threading.Timer(delay, self._commit_manual_segment)
            timer.daemon = True
            self._manual_commit_timer = timer
        if previous is not None:
            previous.cancel()
        timer.start()

    def _commit_manual_segment(self) -> None:
        with self._manual_segment_lock:
            self._manual_commit_timer = None
            if self._manual_segment_active or not self._manual_segment_ending:
                return
            transcript = self._manual_final_text or self._manual_preview_text
            self._manual_segment_ending = False
            self._manual_final_text = ""
            self._manual_preview_text = ""
        cleaned = clean_transcript(transcript)
        if not cleaned:
            self._emit("transcript_partial", text="")
            self._emit("status", message="本次没有识别到有效语音，按空格重新收音")
            return
        # A deliberate button press is an explicit question boundary. Do not
        # merge it back into the preceding system-audio or microphone turn.
        with self._dedupe_lock:
            self._question_merger.break_sequence()
            self._last_queued_transcript = ""
            self._last_queued_at = 0.0
        self._queue_complete_question(cleaned)

    def _finish_task(self) -> None:
        with self._connection_lock:
            connection = self._connection
        if not connection or self._finishing:
            return
        self._finishing = True
        try:
            with self._send_lock:
                connection.send(json.dumps(build_session_finish(), ensure_ascii=False))
        except Exception as exc:
            logger.debug("Ignoring Bailian session.finish failure: %s", exc)

    def push_pcm16(self, pcm: bytes) -> None:
        """Queue PCM without ever blocking the browser capture bridge."""
        if self._stop.is_set() or not pcm:
            return
        if self.browser_bridge and self._browser_capture_active.is_set():
            self._note_browser_pcm()
        # PCM16 samples must end on a 2-byte boundary. One malformed browser
        # frame shouldn't terminate a live interview.
        if len(pcm) % 2:
            pcm = pcm[:-1]
        if not pcm:
            return
        item = (time.monotonic(), bytes(pcm))
        try:
            self._audio_queue.put_nowait(item)
        except queue.Full:
            # Preserve real-time semantics: discard the oldest audio instead of
            # accumulating lag or blocking the local WebSocket receive thread.
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(item)
            except queue.Full:
                logger.debug("Dropping one PCM chunk because the send queue stayed full")

    def _send_audio(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                return
            captured_at, pcm = item
            while not self._stop.is_set():
                with self._connection_lock:
                    audio_not_before = self._audio_not_before
                if captured_at < audio_not_before:
                    break
                if time.monotonic() - captured_at > _AUDIO_MAX_AGE_SECONDS:
                    break
                if not self._ready.wait(timeout=0.05):
                    continue
                with self._connection_lock:
                    connection = self._connection
                if connection is None:
                    continue
                try:
                    with self._send_lock:
                        # Re-check after acquiring the send lock because a
                        # reconnect may have replaced the connection meanwhile.
                        with self._connection_lock:
                            if self._connection is not connection or not self._ready.is_set():
                                continue
                        connection.send(json.dumps(build_audio_append(pcm), ensure_ascii=False))
                except Exception as exc:
                    logger.warning("Bailian audio send failed; reconnecting: %s", exc)
                    self._mark_connection_lost(connection, f"音频发送失败：{exc}")
                break

    def _receive_events(self, connection=None) -> None:
        if connection is None:
            with self._connection_lock:
                connection = self._connection
        if connection is None:
            return
        try:
            for message in connection:
                if isinstance(message, bytes):
                    continue
                try:
                    payload = json.loads(message)
                except (TypeError, json.JSONDecodeError):
                    continue
                event = parse_realtime_event(payload)
                if event.kind == "created":
                    self._emit("status", message="百炼已连接，正在配置实时识别…")
                elif event.kind == "ready":
                    with self._connection_lock:
                        if self._connection is connection:
                            self._ready.set()
                elif event.kind == "speech_started":
                    if self.capture_mode == "microphone":
                        continue
                    if self._question_buffer.note_speech_started():
                        self._emit("status", message="面试官继续说话，正在合并完整问题…")
                    else:
                        self._emit("status", message="检测到面试官说话，正在实时识别…")
                elif event.kind == "speech_stopped":
                    if self.capture_mode != "microphone":
                        self._question_buffer.note_speech_stopped()
                        self._emit("status", message="检测到停顿，正在确认问题是否说完…")
                elif event.kind == "partial":
                    if self.capture_mode == "microphone":
                        with self._manual_segment_lock:
                            if not (
                                self._manual_segment_active
                                or self._manual_segment_ending
                            ):
                                continue
                            preview = merge_transcript_parts(
                                self._manual_final_text,
                                event.text,
                            )
                            self._manual_preview_text = preview
                        self._emit("transcript_partial", text=preview or event.text)
                    else:
                        preview = self._question_buffer.preview_with_partial(event.text)
                        self._emit("transcript_partial", text=preview or event.text)
                elif event.kind == "final":
                    if event.text:
                        cleaned = clean_transcript(event.text)
                        if cleaned:
                            if self.capture_mode == "microphone":
                                with self._manual_segment_lock:
                                    if not (
                                        self._manual_segment_active
                                        or self._manual_segment_ending
                                    ):
                                        continue
                                    self._manual_final_text = merge_transcript_parts(
                                        self._manual_final_text,
                                        cleaned,
                                    )
                                    self._manual_preview_text = self._manual_final_text
                                    ending = self._manual_segment_ending
                                    preview = self._manual_final_text
                                self._emit("transcript_partial", text=preview)
                                if ending:
                                    self._schedule_manual_commit(0.18)
                            else:
                                pending = self._question_buffer.add_final(cleaned)
                                if pending:
                                    self._emit("transcript_partial", text=pending)
                                    self._emit("status", message="正在等待面试官补充或确认问题…")
                    elif self.capture_mode != "microphone":
                        # Some sessions send an empty completed transcript
                        # after VAD restart.  Treat it as an end boundary so a
                        # previously paused pending final cannot hang forever.
                        self._question_buffer.note_speech_stopped()
                elif event.kind == "transcription_failed":
                    logger.warning("Bailian rejected one transcription segment: %s", event.text)
                    if self.capture_mode == "microphone":
                        with self._manual_segment_lock:
                            ending = self._manual_segment_ending
                            has_preview = bool(self._manual_preview_text)
                        if ending and has_preview:
                            self._schedule_manual_commit(0.05)
                        else:
                            self._emit("transcript_partial", text="")
                            self._emit("status", message="本段语音识别失败，按空格重新收音")
                    else:
                        self._question_buffer.discard_pending()
                        self._emit("transcript_partial", text="")
                        self._emit("status", message="本段语音识别失败，已继续监听")
                elif event.kind == "error":
                    fatal = is_fatal_connection_error(event.text)
                    self._mark_connection_lost(connection, event.text, fatal=fatal)
                    return
                elif event.kind == "closed":
                    if not self._finishing:
                        self._mark_connection_lost(connection, "百炼实时转写会话意外结束")
                    return
        except Exception as exc:
            if not self._stop.is_set():
                logger.warning("Bailian receive loop ended; reconnecting: %s", exc)
                self._mark_connection_lost(connection, f"接收连接中断：{exc}")

    def _mark_connection_lost(self, connection, message: str, *, fatal: bool = False) -> None:
        first_notice = False
        with self._connection_lock:
            if connection is not None and self._connection is not connection:
                return
            first_notice = not self._connection_lost.is_set()
            if first_notice:
                self._audio_not_before = time.monotonic()
            if not self._connection_error:
                self._connection_error = message
            self._fatal_connection_error = self._fatal_connection_error or fatal
            if not self._ready.is_set():
                self._startup_error = message
            self._ready.clear()
            self._connection_lost.set()
        if first_notice:
            discarded_chunks = self._discard_buffered_audio()
            if discarded_chunks:
                logger.info(
                    "Discarded %s queued PCM chunks after ASR connection loss",
                    discarded_chunks,
                )
            discarded = self._question_buffer.discard_pending()
            if discarded:
                logger.info("Discarded an incomplete ASR turn after connection loss")
            # A provider partial cannot safely continue in a new ASR session.
            self._emit("transcript_partial", text="")

    def _discard_buffered_audio(self) -> int:
        discarded = 0
        while True:
            try:
                item = self._audio_queue.get_nowait()
            except queue.Empty:
                return discarded
            if item is None:
                try:
                    self._audio_queue.put_nowait(None)
                except queue.Full:
                    pass
                return discarded
            discarded += 1

    def _queue_complete_question(self, transcript: str) -> None:
        corrected, corrections = correct_domain_terms(transcript, self.hotwords)
        if not corrected:
            return
        now = time.monotonic()
        duplicate = False
        control_intent = ""
        rejected_text = ""
        queue_full = False
        validator = self.question_validator

        def validate(candidate: str) -> bool:
            if validator is None:
                return True
            try:
                return validator(candidate)
            except Exception:
                # A heuristic gate must never terminate the ASR commit thread.
                # Failing open here is safer than losing every later question.
                logger.exception("Question validator failed; accepting ASR prompt")
                return True

        with self._dedupe_lock:
            if self._stop.is_set():
                return
            dispatch = self._question_merger.submit(
                corrected,
                arrived_at=now,
                validator=validate if validator is not None else None,
            )
            if dispatch is None:
                duplicate = True
            elif dispatch.intent == "rejected":
                rejected_text = dispatch.question
            elif not dispatch.should_answer:
                # A bare "skip/switch" command has no model prompt, but it
                # still invalidates the answer currently streaming and any
                # automatic questions waiting behind it.
                self._latest_asr_generation += 1
                self._question_queue.discard_waiting_asr()
                self._last_queued_transcript = ""
                self._last_queued_at = 0.0
                control_intent = dispatch.intent
            else:
                duplicate = bool(
                    not dispatch.is_revision
                    and dispatch.intent != "switch"
                    and now - self._last_queued_at <= 15
                    and _near_duplicate_transcript(
                        corrected, self._last_queued_transcript
                    )
                )
            if not duplicate and dispatch is not None and dispatch.should_answer:
                previous_corrections = (
                    self._turn_corrections.get(dispatch.turn_id, ())
                    if dispatch.is_revision
                    else ()
                )
                merged_corrections = tuple(
                    dict.fromkeys([*previous_corrections, *corrections])
                )
                self._latest_asr_generation += 1
                generation = self._latest_asr_generation
                queued = self._question_queue.put_latest_asr(
                    _QueuedQuestion(
                        turn_id=dispatch.turn_id,
                        revision=dispatch.revision,
                        transcript=dispatch.question,
                        corrections=merged_corrections,
                        generation=generation,
                        intent=dispatch.intent,
                        supersedes_turn_id=dispatch.supersedes_turn_id,
                        validated=validator is not None,
                    )
                )
                queue_full = queued < 0
                if not queue_full:
                    self._turn_corrections[dispatch.turn_id] = merged_corrections
                    self._last_queued_transcript = dispatch.question
                    self._last_queued_at = now
        if duplicate or dispatch is None:
            self._emit("status", message="已忽略重复识别结果，继续监听")
            return
        if rejected_text:
            preview = rejected_text[:32] + ("…" if len(rejected_text) > 32 else "")
            self._emit("status", message=f"已忽略非面试内容：{preview}")
            return
        if control_intent:
            self._emit("transcript_partial", text="")
            self._emit(
                "status",
                message=(
                    "已跳过当前问题，继续监听"
                    if control_intent == "cancel"
                    else "已切换问题，继续监听"
                ),
            )
            return
        if queue_full:
            self._emit("status", message="手动问题队列已满，本次语音问题已跳过")
            return

    @staticmethod
    def _coerce_question_job(
        item: _QueuedQuestion | tuple[str, list[tuple[str, str]]],
    ) -> _QueuedQuestion:
        if isinstance(item, _QueuedQuestion):
            return item
        transcript, corrections = item
        return _QueuedQuestion(
            turn_id=uuid4().hex,
            revision=1,
            transcript=transcript,
            corrections=tuple(corrections),
        )

    @staticmethod
    def _event_identity(job: _QueuedQuestion) -> dict:
        return {
            "turn_id": job.turn_id,
            "revision": job.revision,
            "is_revision": job.is_revision,
            "origin": job.origin,
            "intent": job.intent,
            "supersedes_turn_id": job.supersedes_turn_id,
        }

    def _job_is_current(self, job: _QueuedQuestion) -> bool:
        if self._stop.is_set():
            return False
        if job.origin == "asr" and job.generation:
            if job.generation != self._latest_asr_generation:
                return False
        if job.is_revision:
            return self._question_merger.latest_revision(job.turn_id) <= job.revision
        return True

    def _emit_for_job(self, job: _QueuedQuestion, kind: str, **payload) -> bool:
        """Publish only while ``job`` is still the newest automatic prompt."""

        # Do not hold the ingress/dedupe lock while calling an external event
        # sink. SharedInterviewState can submit a manual question while holding
        # its own lock, so doing so would invert those locks and deadlock.  The
        # generation integer is replaced atomically in CPython; this check is
        # the publication linearization point.
        if not self._job_is_current(job):
            return False
        self._emit(kind, **payload)
        return True

    def _process_questions(self) -> None:
        while True:
            try:
                item = self._question_queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            if item is None:
                return
            if self._stop.is_set():
                continue
            job = self._coerce_question_job(item)
            transcript = job.transcript
            corrections = list(job.corrections)
            identity = self._event_identity(job)
            if not self._job_is_current(job):
                # A newer correction/question replaced this waiting job before
                # its model call began.
                continue
            try:
                is_manual = job.origin == "manual"
                if not is_manual and not job.is_revision and self._is_duplicate(transcript):
                    self._emit("status", message="已忽略重复问题，继续监听")
                    continue
                if (
                    not is_manual
                    and not job.validated
                    and self.question_validator
                    and not self.question_validator(transcript)
                ):
                    preview = transcript[:32] + ("…" if len(transcript) > 32 else "")
                    self._emit("status", message=f"已忽略非面试内容：{preview}")
                    continue
                if not self._job_is_current(job):
                    continue
                revision_refresh = (
                    job.is_revision and job.turn_id in self._presented_turn_ids
                )
                if revision_refresh:
                    # Do not expose an update until it has survived stale/stop
                    # checks and the same prompt validator as a normal turn.
                    if not self._emit_for_job(
                        job,
                        "question_merge",
                        question=transcript,
                        corrections=corrections,
                        **identity,
                    ):
                        continue
                if is_manual:
                    # A typed turn separates two speech turns. Clear the worker
                    # dedupe state here (rather than only at submit time) so an
                    # earlier queued ASR job cannot restore a stale comparison.
                    self._last_transcript = ""
                    self._last_transcript_at = 0.0
                else:
                    self._last_transcript = transcript
                    self._last_transcript_at = time.monotonic()
                if not is_manual:
                    # A typed job must not erase a live ASR partial which may be
                    # arriving while the single answer worker reaches this item.
                    if not self._emit_for_job(
                        job,
                        "transcript",
                        text=transcript,
                        corrections=corrections,
                        **identity,
                    ):
                        continue
                if not revision_refresh:
                    if not self._emit_for_job(
                        job,
                        "answer_start",
                        question=transcript,
                        corrections=corrections,
                        **identity,
                    ):
                        continue
                    self._presented_turn_ids.add(job.turn_id)
                    if len(self._presented_turn_ids) > 512:
                        self._presented_turn_ids.pop()
                    self._emit_for_job(
                        job,
                        "status",
                        message=(
                            "正在生成手动问题的答案…"
                            if is_manual
                            else "DeepSeek 正在生成答案…"
                        ),
                    )
                else:
                    self._emit_for_job(
                        job,
                        "status",
                        message="正在根据迟到补充刷新本题答案…",
                    )
                streamed_parts: list[str] = []

                def on_delta(delta: str) -> None:
                    if not self._emit_for_job(
                        job,
                        "answer_delta",
                        question=transcript,
                        delta=delta,
                        **identity,
                    ):
                        raise _QuestionSuperseded
                    streamed_parts.append(delta)

                def on_silent_delta(_delta: str) -> None:
                    # Revisions keep the first-pass answer visible, but still
                    # use a stream so a newer revision/question can interrupt
                    # the network read and release Pipeline's answer lock.
                    if not self._job_is_current(job):
                        raise _QuestionSuperseded

                try:
                    answer, sources = invoke_answer(
                        self.answer,
                        transcript,
                        # Keep the first usable answer visible while a merged
                        # revision is generated. The final event replaces it.
                        on_delta=on_silent_delta if revision_refresh else on_delta,
                        turn_id=job.turn_id,
                        revision=job.revision,
                        accepts_turn_metadata=self._answer_accepts_turn_metadata,
                    )
                except Exception as first_exc:
                    if isinstance(first_exc, _QuestionSuperseded):
                        continue
                    if not self._job_is_current(job):
                        continue
                    # Retrying after visible SSE deltas must be silent; otherwise
                    # the candidate would see the beginning of the answer twice.
                    if (
                        streamed_parts
                        and isinstance(first_exc, DeepSeekError)
                        and not self._stop.is_set()
                    ):
                        logger.warning(
                            "Streamed answer was interrupted; retrying once without deltas: %s",
                            first_exc,
                        )
                        self._emit_for_job(
                            job,
                            "status",
                            message="答案连接波动，正在恢复完整答案…",
                        )
                        try:
                            answer, sources = invoke_answer(
                                self.answer,
                                transcript,
                                on_delta=None,
                                turn_id=job.turn_id,
                                revision=job.revision,
                                accepts_turn_metadata=self._answer_accepts_turn_metadata,
                            )
                        except Exception as retry_exc:
                            if not self._job_is_current(job):
                                continue
                            logger.warning("Silent answer recovery failed: %s", retry_exc)
                            self._emit_for_job(
                                job,
                                "answer_failed",
                                question=transcript,
                                partial="".join(streamed_parts),
                                message=f"{type(retry_exc).__name__}: {retry_exc}",
                                corrections=corrections,
                                **identity,
                            )
                            if not self._stop.is_set():
                                self._emit_for_job(
                                    job,
                                    "status",
                                    message="答案生成失败，已保留已有内容并继续监听",
                                )
                            continue
                    else:
                        logger.warning("Answer generation failed: %s", first_exc)
                        self._emit_for_job(
                            job,
                            "answer_failed",
                            question=transcript,
                            partial="".join(streamed_parts),
                            message=f"{type(first_exc).__name__}: {first_exc}",
                            corrections=corrections,
                            **identity,
                        )
                        if not self._stop.is_set():
                            self._emit_for_job(
                                job,
                                "status",
                                message="答案生成失败，已继续监听",
                            )
                        continue
                if not self._emit_for_job(
                    job,
                    "answer",
                    question=transcript,
                    text=answer,
                    sources=sources,
                    corrections=corrections,
                    **identity,
                ):
                    continue
                if not self._stop.is_set():
                    self._emit_for_job(
                        job,
                        "status",
                        message=(
                            "手动问题回答完成，百炼继续实时识别"
                            if is_manual
                            else "百炼正在实时识别，等待下一道题"
                        ),
                    )
            except Exception as exc:
                if not self._job_is_current(job):
                    continue
                logger.exception("Unexpected Bailian question-processing failure")
                self._emit_for_job(
                    job,
                    "answer_failed",
                    question=transcript,
                    message=f"{type(exc).__name__}: {exc}",
                    **identity,
                )
                if not self._stop.is_set():
                    self._emit_for_job(
                        job,
                        "status",
                        message="本题处理失败，已继续监听",
                    )

    def _is_duplicate(self, transcript: str) -> bool:
        normalized = "".join(transcript.lower().split())
        previous = "".join(self._last_transcript.lower().split())
        if not previous or time.monotonic() - self._last_transcript_at > 15:
            return False
        return _near_duplicate_transcript(normalized, previous)
