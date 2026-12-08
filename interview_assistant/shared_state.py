from __future__ import annotations

import copy
import ipaddress
import logging
import threading
import time
from collections.abc import Mapping
from typing import Protocol

from .overlay_channel import OverlayStateChannel


logger = logging.getLogger(__name__)
_OVERLAY_HISTORY_LIMIT = 40
_OVERLAY_RETRY_MIN_SECONDS = 0.25
_OVERLAY_RETRY_MAX_SECONDS = 5.0


def _discard_listener_event(_event) -> None:
    """Consume events from a superseded worker without growing its fallback queue."""


class SharedStateListener(Protocol):
    @property
    def running(self) -> bool: ...

    def set_event_sink(self, event_sink) -> None: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def submit_manual_question(self, question: str) -> str: ...


class SharedInterviewState:
    """Process-owned interview state shared by the controller and viewers.

    Listener events arrive from native Python threads, so recognition and
    answer streaming continue even when a browser minimises a Streamlit tab.
    The optional publisher thread only coalesces overlay writes and emits a
    heartbeat; it never touches Streamlit session state.
    """

    def __init__(
        self,
        overlay_channel: OverlayStateChannel | None = None,
        *,
        overlay_min_interval: float = 0.05,
        heartbeat_interval: float = 1.0,
    ) -> None:
        self._lock = threading.RLock()
        self._snapshot = self._empty_snapshot()
        self._overlay_channel = overlay_channel
        self._overlay_min_interval = overlay_min_interval
        self._heartbeat_interval = heartbeat_interval
        self._listener: SharedStateListener | None = None
        self._listener_generation = 0
        self._manual_submission_generation: int | None = None
        self._revision_backups: dict[int, dict] = {}
        self._overlay_dirty = False
        self._last_overlay_write = 0.0
        self._last_overlay_attempt = 0.0
        self._next_overlay_retry_at = 0.0
        self._overlay_retry_delay = _OVERLAY_RETRY_MIN_SECONDS
        self._overlay_failure_reported = False
        self._publisher_wake = threading.Event()
        self._publisher_stop = threading.Event()
        self._publisher_thread: threading.Thread | None = None
        if self._overlay_channel is not None:
            self._write_overlay(self._snapshot)

    @staticmethod
    def _empty_snapshot() -> dict:
        return {
            "history": [],
            "answer_sequence": 0,
            "listener_status": "等待主电脑开始面试",
            "live_transcript": "",
            "draft_question": "",
            "draft_answer": "",
            "draft_corrections": [],
            "draft_origin": "asr",
            # A logical speech turn keeps the same ID when a late fragment is
            # merged into it.  These fields let every viewer render a refresh
            # of an existing answer without inventing a second cursor row.
            "draft_turn_id": "",
            "draft_revision": 0,
            "draft_revision_of": None,
            "state_revision": 0,
            "updated_at": 0.0,
        }

    def publish(self, **values) -> None:
        allowed = set(self._snapshot) - {"updated_at", "state_revision"}
        with self._lock:
            for key, value in values.items():
                if key in allowed:
                    self._snapshot[key] = copy.deepcopy(value)
            if "history" in values:
                self._revision_backups.clear()
            self._snapshot["state_revision"] = self._safe_nonnegative_int(
                self._snapshot.get("state_revision"), default=0
            ) + 1
            self._snapshot["updated_at"] = time.time()
            overlay_snapshot = self._overlay_snapshot_locked()
        self._write_overlay(overlay_snapshot)

    def import_seed_if_pristine(self, seed: Mapping) -> bool:
        """Atomically import legacy UI state only into a fresh shared state."""
        with self._lock:
            if not self._is_pristine_locked():
                return False
            self._replace_from_seed_locked(seed)
            self._mark_changed_locked()
            overlay_snapshot = self._overlay_snapshot_locked()
        self._write_overlay(overlay_snapshot)
        return True

    @property
    def listener(self) -> SharedStateListener | None:
        with self._lock:
            return self._listener

    @property
    def listener_running(self) -> bool:
        listener = self.listener
        return bool(listener and listener.running)

    def attach_listener(
        self,
        listener: SharedStateListener,
        *,
        seed: Mapping | None = None,
        status: str = "正在启动",
    ) -> None:
        """Make a listener process-owned and route all future events here.

        Attach before ``listener.start()`` so even the first connection status
        is captured. A seed is intended only when starting a fresh listener and
        lets existing history survive the migration from UI-owned state.
        """
        previous: SharedStateListener | None
        with self._lock:
            previous = self._listener
            # Once this process has received an answer it is authoritative.
            # A Streamlit session can be minutes behind after its tab was
            # minimised; importing that stale session while restarting the
            # listener would otherwise silently delete answers produced in the
            # background.  The seed exists only for the one-time migration from
            # UI-owned state into a fresh process-owned state object.
            if seed is not None and self._is_pristine_locked():
                self._replace_from_seed_locked(seed)
            self._listener = listener
            self._listener_generation += 1
            generation = self._listener_generation
            self._manual_submission_generation = None
            self._snapshot["listener_status"] = status
            self._snapshot["live_transcript"] = ""
            self._clear_draft_locked()
            self._mark_changed_locked()
        listener.set_event_sink(
            lambda event: self.apply_event(
                event,
                _source=listener,
                _generation=generation,
            )
        )
        if previous is not None and previous is not listener:
            previous.set_event_sink(_discard_listener_event)
            if previous.running:
                previous.stop()
        self._ensure_publisher()
        self._publisher_wake.set()

    def start_attached_listener(self, listener: SharedStateListener) -> bool:
        """Start only if ``listener`` still owns the current generation.

        With two local controller tabs, one tab can replace a listener in the
        narrow gap between another tab's attach() and start().  Starting the
        superseded service would clear its stop flag and create an invisible
        orphan which keeps capturing audio.  Holding the state lock across the
        identity check and the quick Thread.start() operation closes that gap.
        """
        with self._lock:
            if listener is not self._listener:
                return False
            try:
                listener.start()
            except Exception:
                try:
                    listener.stop()
                except Exception:
                    pass
                if listener is self._listener:
                    try:
                        listener.set_event_sink(_discard_listener_event)
                    except Exception:
                        pass
                    self._listener = None
                    self._listener_generation += 1
                    self._manual_submission_generation = None
                    self._snapshot["listener_status"] = "监听启动失败"
                    self._mark_changed_locked()
                self._ensure_publisher()
                self._publisher_wake.set()
                raise
            self._manual_submission_generation = self._listener_generation
            return True

    def submit_manual_question(self, question: str) -> str:
        """Atomically append a typed question to the active listener FIFO."""

        value = str(question or "").strip()
        if not value:
            raise ValueError("请输入手动问题")
        with self._lock:
            listener = self._listener
            generation = self._listener_generation
            if (
                listener is None
                or self._manual_submission_generation != generation
                or not listener.running
            ):
                raise RuntimeError("监听未运行或正在停止，无法加入手动问题")
            # The call only validates and performs Queue.put. Keeping it in this
            # lock scope prevents attach/stop from switching the target between
            # the identity check and insertion; answer generation stays in the
            # listener's background worker.
            return listener.submit_manual_question(value)

    def stop_listener(self, status: str = "正在停止") -> None:
        with self._lock:
            listener = self._listener
            generation = self._listener_generation
            # Close manual ingress before releasing the state lock. The old
            # listener remains attached so its in-flight final answer can still
            # reach the shared snapshot while stop completes.
            self._manual_submission_generation = None
        if listener is not None:
            listener.stop()
        # Another local controller can start a replacement while stop() is in
        # progress.  Never let the old stop action overwrite the replacement's
        # status after that hand-off.
        with self._lock:
            if listener is not self._listener or generation != self._listener_generation:
                return
            self._snapshot["listener_status"] = status
            self._mark_changed_locked()
        self._ensure_publisher()
        self._publisher_wake.set()

    def apply_event(
        self,
        event: Mapping,
        *,
        _source: SharedStateListener | None = None,
        _generation: int | None = None,
    ) -> None:
        """Thread-safely reduce one audio-service event into the shared snapshot."""
        kind = str(event.get("kind") or "")
        with self._lock:
            if _source is not None and (
                _source is not self._listener or _generation != self._listener_generation
            ):
                return
            if kind == "status":
                self._snapshot["listener_status"] = str(event.get("message") or "")
            elif kind == "answer_failed":
                self._record_failed_answer_locked(event)
            elif kind == "error":
                message = str(event.get("message") or "未知监听错误")
                self._snapshot["listener_status"] = f"监听错误：{message}"
                self._snapshot["live_transcript"] = ""
                self._add_answer_locked(
                    {
                        "time": str(event.get("time") or time.strftime("%H:%M:%S")),
                        "question": "监听错误",
                        "answer": message,
                        "sources": [],
                        "listener_error": True,
                    }
                )
            elif kind == "transcript_partial":
                self._snapshot["live_transcript"] = str(event.get("text") or "")
                self._snapshot["listener_status"] = "百炼正在实时识别…"
            elif kind == "transcript":
                text = str(event.get("text") or "")
                self._snapshot["live_transcript"] = ""
                prefix = "已提交" if event.get("origin") == "manual" else "已识别"
                self._snapshot["listener_status"] = f"{prefix}：{text}"
            elif kind == "question_merge":
                self._merge_question_locked(event)
            elif kind == "answer_start":
                self._start_answer_locked(event)
            elif kind == "answer_delta":
                self._append_answer_delta_locked(event)
            elif kind == "answer":
                answer_id = self._upsert_answer_locked(
                    {
                        "time": str(event.get("time") or time.strftime("%H:%M:%S")),
                        "question": str(event.get("question") or ""),
                        "answer": str(event.get("text") or ""),
                        "sources": copy.deepcopy(event.get("sources") or []),
                        "corrections": copy.deepcopy(event.get("corrections") or []),
                        "origin": str(event.get("origin") or "asr"),
                        "turn_id": self._event_turn_id(event) or "",
                        "revision": self._event_revision(event),
                    },
                    target_id=self._event_target_id(event),
                )
                # A late fragment can arrive just before the fast first pass
                # finishes. In that race the revision draft predates its
                # history row, so link it as soon as the row gets an ID.
                event_turn_id = self._event_turn_id(event)
                draft_turn_id = str(self._snapshot.get("draft_turn_id") or "")
                event_revision = self._event_revision(event)
                draft_revision = self._safe_nonnegative_int(
                    self._snapshot.get("draft_revision"), default=0
                )
                if (
                    event_turn_id
                    and event_turn_id == draft_turn_id
                    and event_revision is not None
                    and event_revision < draft_revision
                ):
                    self._snapshot["draft_revision_of"] = answer_id
                if self._event_matches_draft_locked(event):
                    self._clear_draft_locked()
            else:
                return
            self._mark_changed_locked()
        self._ensure_publisher()
        self._publisher_wake.set()

    def record_answer(self, item: Mapping) -> int:
        """Add or revise an answer using the same stable ID allocator as audio events.

        Supplying an existing ``turn_id`` (or ``revision_of``/``answer_id``)
        updates that row in place.  Callers which omit them retain the legacy
        append-only behaviour.
        """
        with self._lock:
            value = dict(item)
            answer_id = self._upsert_answer_locked(
                value,
                target_id=self._event_target_id(value),
            )
            self._mark_changed_locked()
        self._ensure_publisher()
        self._publisher_wake.set()
        return answer_id

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._snapshot)

    def close(self, *, stop_listener: bool = False, timeout: float = 1.0) -> None:
        listener = self.listener
        if stop_listener and listener is not None:
            listener.stop()
        self._publisher_stop.set()
        self._publisher_wake.set()
        thread = self._publisher_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        if self._overlay_channel is not None:
            self._overlay_channel.close()

    def _replace_from_seed_locked(self, seed: Mapping) -> None:
        for key in set(self._snapshot) - {"updated_at"}:
            if key in seed:
                self._snapshot[key] = copy.deepcopy(seed[key])
        if not isinstance(self._snapshot["history"], list):
            self._snapshot["history"] = []
        if not isinstance(self._snapshot["draft_corrections"], list):
            self._snapshot["draft_corrections"] = []
        self._snapshot["draft_origin"] = str(
            self._snapshot.get("draft_origin") or "asr"
        )
        self._snapshot["draft_turn_id"] = str(
            self._snapshot.get("draft_turn_id") or ""
        )
        self._snapshot["draft_revision"] = self._safe_nonnegative_int(
            self._snapshot.get("draft_revision"),
            default=0,
        )
        draft_revision_of = self._snapshot.get("draft_revision_of")
        if not isinstance(draft_revision_of, int) or isinstance(draft_revision_of, bool):
            self._snapshot["draft_revision_of"] = None
        self._snapshot["state_revision"] = self._safe_nonnegative_int(
            self._snapshot.get("state_revision"),
            default=0,
        )
        self._repair_sequence_locked()

    def _is_pristine_locked(self) -> bool:
        """Return whether importing legacy UI state cannot discard newer work."""
        return (
            self._listener is None
            and not self._snapshot["history"]
            and not self._snapshot["draft_question"]
            and not self._snapshot["draft_answer"]
            and int(self._snapshot.get("answer_sequence") or 0) == 0
        )

    def _add_answer_locked(self, item: dict) -> int:
        self._repair_sequence_locked()
        self._snapshot["answer_sequence"] += 1
        answer_id = self._snapshot["answer_sequence"]
        item["id"] = answer_id
        item.setdefault("time", time.strftime("%H:%M:%S"))
        item.setdefault("question", "")
        item.setdefault("answer", "")
        item.setdefault("sources", [])
        self._snapshot["history"].insert(0, copy.deepcopy(item))
        return answer_id

    def _upsert_answer_locked(self, item: dict, *, target_id: int | None = None) -> int:
        """Insert a new turn or atomically replace the answer for an old turn."""
        turn_id = str(item.get("turn_id") or "").strip()
        target = self._find_history_item_locked(turn_id=turn_id, answer_id=target_id)
        if target is None:
            supplied_revision = self._optional_nonnegative_int(item.get("revision"))
            if turn_id:
                item["turn_id"] = turn_id
            else:
                item.pop("turn_id", None)
            if supplied_revision is not None:
                item["revision"] = supplied_revision
            else:
                item.pop("revision", None)
            return self._add_answer_locked(item)

        current_revision = self._safe_nonnegative_int(target.get("revision"), default=0)
        pending_revision = self._safe_nonnegative_int(
            target.get("pending_revision"), default=current_revision
        )
        supplied_revision = self._optional_nonnegative_int(item.get("revision"))
        revision_floor = max(current_revision, pending_revision)
        if supplied_revision is not None and supplied_revision < revision_floor:
            # A slow first-pass generation must not overwrite a newer merged answer.
            return int(target["id"])
        incoming_revision = (
            supplied_revision
            if supplied_revision is not None
            else max(current_revision + 1, pending_revision)
        )

        preserved_id = int(target["id"])
        original_time = target.get("time")
        previous_answer = str(target.get("answer") or "")
        previous_question = str(target.get("question") or "")
        replacement = copy.deepcopy(item)
        replacement["id"] = preserved_id
        replacement["time"] = original_time or replacement.get("time") or time.strftime("%H:%M:%S")
        replacement["updated_time"] = str(item.get("time") or time.strftime("%H:%M:%S"))
        replacement["turn_id"] = turn_id or str(target.get("turn_id") or "")
        replacement["revision"] = incoming_revision
        replacement["revision_count"] = self._safe_nonnegative_int(
            target.get("revision_count"), default=0
        ) + int(
            replacement.get("question", "") != previous_question
            or replacement.get("answer", "") != previous_answer
            or incoming_revision > current_revision
        )
        replacement.setdefault("question", previous_question)
        replacement.setdefault("answer", previous_answer)
        replacement.setdefault("sources", copy.deepcopy(target.get("sources") or []))
        replacement.pop("revision_pending", None)
        replacement.pop("pending_revision", None)
        replacement.pop("refresh_failure_message", None)
        # Replace the mapping at its current list position. Cursor selections in
        # the web, phone and desktop overlay therefore keep pointing at it.
        index = self._snapshot["history"].index(target)
        self._snapshot["history"][index] = replacement
        self._revision_backups.pop(preserved_id, None)
        return preserved_id

    def _merge_question_locked(self, event: Mapping) -> None:
        """Merge a late speech fragment into its logical turn without a new row."""
        question = str(event.get("question") or "").strip()
        if not question:
            return
        turn_id = self._event_turn_id(event)
        target_id = self._event_target_id(event)
        target = self._find_history_item_locked(turn_id=turn_id, answer_id=target_id)
        incoming_revision = self._event_revision(event)

        if target is not None:
            current_revision = self._safe_nonnegative_int(target.get("revision"), default=0)
            pending_revision = self._safe_nonnegative_int(
                target.get("pending_revision"), default=current_revision
            )
            if incoming_revision is not None and incoming_revision < max(
                current_revision, pending_revision
            ):
                return
            revision = (
                incoming_revision
                if incoming_revision is not None
                else max(current_revision, pending_revision) + 1
            )
            self._capture_revision_backup_locked(target)
            target["question"] = question
            target["revision_pending"] = True
            target["pending_revision"] = revision
            self._snapshot["draft_question"] = question
            self._snapshot["draft_answer"] = ""
            self._snapshot["draft_corrections"] = copy.deepcopy(
                event.get("corrections") or []
            )
            self._snapshot["draft_origin"] = str(
                event.get("origin") or target.get("origin") or "asr"
            )
            self._snapshot["draft_turn_id"] = turn_id or str(target.get("turn_id") or "")
            self._snapshot["draft_revision"] = revision
            self._snapshot["draft_revision_of"] = int(target["id"])
            self._snapshot["listener_status"] = "已合并补充，正在更新答案…"
            return

        # The merge may race the first answer_start. Keep it as the current
        # draft and let the eventual answer event allocate the only history ID.
        active_revision = self._safe_nonnegative_int(
            self._snapshot.get("draft_revision"), default=0
        )
        if incoming_revision is not None and incoming_revision > active_revision:
            self._snapshot["draft_answer"] = ""
        self._snapshot["draft_question"] = question
        self._snapshot["draft_origin"] = str(event.get("origin") or "asr")
        self._snapshot["draft_turn_id"] = turn_id or self._snapshot["draft_turn_id"]
        if incoming_revision is not None:
            self._snapshot["draft_revision"] = incoming_revision

    def _start_answer_locked(self, event: Mapping) -> None:
        turn_id = self._event_turn_id(event)
        target = self._find_history_item_locked(
            turn_id=turn_id,
            answer_id=self._event_target_id(event),
        )
        revision = self._event_revision(event)
        if target is not None:
            current_revision = self._safe_nonnegative_int(target.get("revision"), default=0)
            pending_revision = self._safe_nonnegative_int(
                target.get("pending_revision"), default=current_revision
            )
            if revision is not None and revision < max(current_revision, pending_revision):
                return
            if revision is None:
                revision = max(current_revision + 1, pending_revision)
            self._capture_revision_backup_locked(target)
            target["revision_pending"] = True
            target["pending_revision"] = revision
        elif revision is None:
            revision = 0

        self._snapshot["draft_question"] = str(event.get("question") or "")
        self._snapshot["draft_answer"] = ""
        self._snapshot["draft_corrections"] = copy.deepcopy(
            event.get("corrections") or []
        )
        self._snapshot["draft_origin"] = str(event.get("origin") or "asr")
        self._snapshot["draft_turn_id"] = turn_id or ""
        self._snapshot["draft_revision"] = revision
        self._snapshot["draft_revision_of"] = int(target["id"]) if target else None

    def _append_answer_delta_locked(self, event: Mapping) -> None:
        event_turn_id = self._event_turn_id(event)
        active_turn_id = str(self._snapshot.get("draft_turn_id") or "")
        event_revision = self._event_revision(event)
        active_revision = self._safe_nonnegative_int(
            self._snapshot.get("draft_revision"), default=0
        )
        if event_turn_id and active_turn_id and event_turn_id != active_turn_id:
            return
        if event_revision is not None and event_revision < active_revision:
            return
        if event_turn_id and not active_turn_id:
            self._snapshot["draft_turn_id"] = event_turn_id
        if event_revision is not None and event_revision > active_revision:
            self._snapshot["draft_answer"] = ""
            self._snapshot["draft_revision"] = event_revision
        question = str(event.get("question") or "")
        if question:
            self._snapshot["draft_question"] = question
        if event.get("origin"):
            self._snapshot["draft_origin"] = str(event["origin"])
        self._snapshot["draft_answer"] += str(event.get("delta") or "")
        revision_target = self._snapshot.get("draft_revision_of")
        if isinstance(revision_target, int) and not isinstance(revision_target, bool):
            target = self._find_history_item_locked(answer_id=revision_target)
            if target is not None and self._snapshot["draft_answer"].strip():
                # Publish a revision through the already selected numeric row.
                # All viewers see first tokens immediately without a duplicate
                # "draft" question; the backup is retained until completion.
                target["question"] = self._snapshot["draft_question"] or target.get(
                    "question", ""
                )
                target["answer"] = self._snapshot["draft_answer"]

    def _capture_revision_backup_locked(self, target: dict) -> None:
        answer_id = target.get("id")
        if not isinstance(answer_id, int) or isinstance(answer_id, bool):
            return
        self._revision_backups.setdefault(
            answer_id,
            {
                "answer": copy.deepcopy(target.get("answer", "")),
                "sources": copy.deepcopy(target.get("sources") or []),
                "corrections": copy.deepcopy(target.get("corrections") or []),
                "failed": bool(target.get("failed")),
                "failure_message": target.get("failure_message"),
            },
        )

    def _find_history_item_locked(
        self,
        *,
        turn_id: str | None = None,
        answer_id: int | None = None,
    ) -> dict | None:
        for item in self._snapshot["history"]:
            if not isinstance(item, dict):
                continue
            if answer_id is not None and item.get("id") == answer_id:
                return item
            if turn_id and str(item.get("turn_id") or "") == turn_id:
                return item
        return None

    @staticmethod
    def _event_turn_id(event: Mapping) -> str | None:
        value = str(event.get("turn_id") or "").strip()
        return value or None

    @classmethod
    def _event_revision(cls, event: Mapping) -> int | None:
        return cls._optional_nonnegative_int(event.get("revision"))

    @classmethod
    def _event_target_id(cls, event: Mapping) -> int | None:
        for key in ("revision_of", "answer_id"):
            value = cls._optional_nonnegative_int(event.get(key))
            if value is not None and value > 0:
                return value
        return None

    def _event_matches_draft_locked(self, event: Mapping) -> bool:
        event_turn_id = self._event_turn_id(event)
        draft_turn_id = str(self._snapshot.get("draft_turn_id") or "")
        if event_turn_id and draft_turn_id:
            if event_turn_id != draft_turn_id:
                return False
            event_revision = self._event_revision(event)
            draft_revision = self._safe_nonnegative_int(
                self._snapshot.get("draft_revision"), default=0
            )
            return event_revision is None or event_revision >= draft_revision
        target_id = self._event_target_id(event)
        if target_id is not None and self._snapshot.get("draft_revision_of") is not None:
            return target_id == self._snapshot["draft_revision_of"]
        return not event_turn_id and target_id is None

    def _clear_draft_locked(self) -> None:
        self._snapshot["draft_question"] = ""
        self._snapshot["draft_answer"] = ""
        self._snapshot["draft_corrections"] = []
        self._snapshot["draft_origin"] = "asr"
        self._snapshot["draft_turn_id"] = ""
        self._snapshot["draft_revision"] = 0
        self._snapshot["draft_revision_of"] = None

    @staticmethod
    def _optional_nonnegative_int(value) -> int | None:
        if isinstance(value, bool) or value is None:
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed >= 0 else None

    @classmethod
    def _safe_nonnegative_int(cls, value, *, default: int) -> int:
        parsed = cls._optional_nonnegative_int(value)
        return default if parsed is None else parsed

    def _record_failed_answer_locked(self, event: Mapping) -> None:
        """Preserve a streamed partial answer when only generation failed.

        Both audio services continue listening after an answer-generation
        exception.  Treating that exception as a fatal listener error used to
        erase the useful partial text and add a misleading “监听错误” row.
        """
        message = str(event.get("message") or "答案生成中断")
        turn_id = self._event_turn_id(event)
        target = self._find_history_item_locked(
            turn_id=turn_id,
            answer_id=self._event_target_id(event),
        )
        if target is None and self._snapshot.get("draft_revision_of") is not None:
            target = self._find_history_item_locked(
                answer_id=self._snapshot["draft_revision_of"]
            )
        if target is not None:
            event_revision = self._event_revision(event)
            current_revision = self._safe_nonnegative_int(
                target.get("revision"), default=0
            )
            pending_revision = self._safe_nonnegative_int(
                target.get("pending_revision"), default=current_revision
            )
            if event_revision is not None and event_revision < max(
                current_revision, pending_revision
            ):
                return
            draft = str(self._snapshot.get("draft_answer") or "")
            supplied_partial = str(event.get("partial") or "")
            partial = supplied_partial if len(supplied_partial) > len(draft) else draft
            partial = partial.rstrip()
            target_id = int(target["id"])
            backup = self._revision_backups.pop(target_id, None)
            if partial:
                target["answer"] = partial
                target["question"] = str(
                    event.get("question")
                    or self._snapshot.get("draft_question")
                    or target.get("question")
                    or ""
                )
                target["revision"] = event_revision or pending_revision
                target["revision_count"] = self._safe_nonnegative_int(
                    target.get("revision_count"), default=0
                ) + 1
                target["failed"] = True
                target["failure_message"] = message
                target.pop("refresh_failure_message", None)
                self._snapshot["listener_status"] = "补充答案更新中断，已保留生成内容；仍在监听"
            else:
                if backup is not None:
                    target["answer"] = backup["answer"]
                    target["sources"] = backup["sources"]
                    target["corrections"] = backup["corrections"]
                    if backup["failed"]:
                        target["failed"] = True
                    else:
                        target.pop("failed", None)
                    if backup["failure_message"] is not None:
                        target["failure_message"] = backup["failure_message"]
                    else:
                        target.pop("failure_message", None)
                target["refresh_failure_message"] = message
                self._snapshot["listener_status"] = "补充答案更新失败，已保留首段答案；仍在监听"
            # A late-answer refresh is best effort. The fast first-pass answer
            # remains much more useful than replacing it with an error row.
            target.pop("revision_pending", None)
            target.pop("pending_revision", None)
            self._snapshot["live_transcript"] = ""
            if self._event_matches_draft_locked(event) or self._snapshot.get("draft_revision_of") == target.get("id"):
                self._clear_draft_locked()
            return
        question = str(event.get("question") or self._snapshot["draft_question"] or "当前问题")
        draft = str(self._snapshot["draft_answer"] or "")
        supplied_partial = str(event.get("partial") or "")
        partial = supplied_partial if len(supplied_partial) > len(draft) else draft
        answer = partial.rstrip() or "（答案尚未生成，请让面试官重复问题或稍后重试）"
        self._add_answer_locked(
            {
                "time": str(event.get("time") or time.strftime("%H:%M:%S")),
                "question": question,
                "answer": answer,
                "sources": copy.deepcopy(event.get("sources") or []),
                "corrections": copy.deepcopy(
                    event.get("corrections") or self._snapshot["draft_corrections"] or []
                ),
                "origin": str(
                    event.get("origin") or self._snapshot.get("draft_origin") or "asr"
                ),
                "turn_id": turn_id or str(self._snapshot.get("draft_turn_id") or ""),
                "revision": self._event_revision(event) or 0,
                "failed": True,
                "failure_message": message,
            }
        )
        self._snapshot["listener_status"] = f"答案生成失败：{message}；仍在监听"
        self._snapshot["live_transcript"] = ""
        self._clear_draft_locked()

    def _repair_sequence_locked(self) -> None:
        numeric_ids = [
            item.get("id")
            for item in self._snapshot["history"]
            if isinstance(item, Mapping)
            and isinstance(item.get("id"), int)
            and not isinstance(item.get("id"), bool)
        ]
        self._snapshot["answer_sequence"] = max(
            int(self._snapshot.get("answer_sequence") or 0),
            max(numeric_ids, default=0),
        )

    def _mark_changed_locked(self) -> None:
        self._snapshot["state_revision"] = self._safe_nonnegative_int(
            self._snapshot.get("state_revision"), default=0
        ) + 1
        self._snapshot["updated_at"] = time.time()
        self._overlay_dirty = True

    def _overlay_snapshot_locked(self) -> dict:
        """Copy only the recent rows needed by the desktop answer navigator."""
        overlay_snapshot = copy.deepcopy(self._snapshot)
        history = overlay_snapshot.get("history")
        if isinstance(history, list) and len(history) > _OVERLAY_HISTORY_LIMIT:
            overlay_snapshot["history"] = history[:_OVERLAY_HISTORY_LIMIT]
        return overlay_snapshot

    def _ensure_publisher(self) -> None:
        if self._overlay_channel is None:
            return
        with self._lock:
            if self._publisher_stop.is_set():
                return
            if self._publisher_thread and self._publisher_thread.is_alive():
                return
            self._publisher_thread = threading.Thread(
                target=self._publisher_loop,
                name="interview-state-publisher",
                daemon=True,
            )
            self._publisher_thread.start()

    def _publisher_loop(self) -> None:
        while not self._publisher_stop.is_set():
            with self._lock:
                now = time.monotonic()
                dirty = self._overlay_dirty
                since_write = time.monotonic() - self._last_overlay_write
                retry_in = max(0.0, self._next_overlay_retry_at - now)
            if retry_in:
                due_in = retry_in
            else:
                due_in = (
                    max(0.0, self._overlay_min_interval - since_write)
                    if dirty
                    else max(0.0, self._heartbeat_interval - since_write)
                )
            self._publisher_wake.wait(due_in)
            self._publisher_wake.clear()
            if self._publisher_stop.is_set():
                return

            with self._lock:
                now = time.monotonic()
                if now < self._next_overlay_retry_at:
                    continue
                dirty = self._overlay_dirty
                since_write = now - self._last_overlay_write
                due = dirty and since_write >= self._overlay_min_interval
                heartbeat_due = since_write >= self._heartbeat_interval
                if not due and not heartbeat_due:
                    continue
                self._snapshot["updated_at"] = time.time()
                overlay_snapshot = self._overlay_snapshot_locked()
                self._overlay_dirty = False
            self._write_overlay(overlay_snapshot)

    def _write_overlay(self, overlay_snapshot: dict) -> None:
        if self._overlay_channel is None:
            return
        attempted_at = time.monotonic()
        with self._lock:
            self._last_overlay_attempt = attempted_at
        try:
            self._overlay_channel.write(overlay_snapshot)
            with self._lock:
                self._last_overlay_write = time.monotonic()
                self._next_overlay_retry_at = 0.0
                self._overlay_retry_delay = _OVERLAY_RETRY_MIN_SECONDS
                self._overlay_failure_reported = False
                if overlay_snapshot.get("state_revision") == self._snapshot.get("state_revision"):
                    self._overlay_dirty = False
        except Exception:
            # The desktop overlay is optional and must never interrupt an interview.
            with self._lock:
                should_report = not self._overlay_failure_reported
                self._overlay_failure_reported = True
                self._overlay_dirty = True
                self._next_overlay_retry_at = attempted_at + self._overlay_retry_delay
                self._overlay_retry_delay = min(
                    _OVERLAY_RETRY_MAX_SECONDS,
                    self._overlay_retry_delay * 2,
                )
            if should_report:
                logger.warning(
                    "Desktop overlay state publishing failed; web answers remain available",
                    exc_info=True,
                )


def is_remote_client_address(value: str | None) -> bool:
    """Treat missing/testing addresses and loopback as the local controller."""
    if not value:
        return False
    normalized = value.strip().strip("[]")
    if normalized.lower() == "localhost":
        return False
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        # Streamlit tests and some local development adapters use a symbolic
        # placeholder here. Real WebSocket clients provide a numeric address.
        return False
    if address.is_loopback:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return not bool(mapped and mapped.is_loopback)
