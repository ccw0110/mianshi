from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable


COMPLETE_DELAY_SECONDS = 0.18
AMBIGUOUS_DELAY_SECONDS = 0.6
INCOMPLETE_DELAY_SECONDS = 2.2
FIRST_FRAGMENT_DELAY_SECONDS = 0.12


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text).strip("，,。.!！?？：:；;、…")


def is_filler_fragment(text: str) -> bool:
    compact = re.sub(r"[\s，,。.!！?？：:；;、…]+", "", text).lower()
    if not compact:
        return True
    without_hesitation = re.sub(r"^(?:嗯+|呃+|额+|啊+)", "", compact)
    fillers = {
        "嗯", "嗯嗯", "呃", "呃呃", "额", "啊", "那个", "这个",
        "就是", "然后", "我想想", "我想一下", "让我想想", "稍等",
        "稍等一下", "等一下",
    }
    return compact in fillers or without_hesitation in fillers or not without_hesitation


def looks_incomplete(text: str) -> bool:
    compact = _compact(text).lower()
    if not compact:
        return True

    complete_endings = (
        "是什么", "指什么", "为什么", "怎么做", "如何做", "怎么实现",
        "如何实现", "怎么解决", "如何解决", "有哪些", "有什么", "多少",
        "怎么样", "怎么看", "区别", "优缺点", "架构", "难点", "效果",
        "结果", "流程", "原理", "作用", "场景", "选型", "吗", "呢", "么",
    )
    if compact.endswith(complete_endings):
        return False
    if re.search(r"(?:什么|为什么|怎么|如何|哪些|多少|是否|能否).+的$", compact):
        return False
    if re.match(r"^(?:请)?(?:介绍一下|说说|讲讲|谈谈|聊聊).+", compact):
        return False

    incomplete_endings = (
        "的", "了", "是", "在", "有", "和", "跟", "与", "或", "把", "被",
        "给", "用", "为", "从", "到", "让", "想", "要", "会", "能", "因为",
        "所以", "但是", "然后", "以及", "或者", "比如", "就是", "关于", "对于",
        "基于", "通过", "使用", "采用", "选择", "负责", "参与", "当时", "最后",
        "后来", "具体", "怎么", "如何",
    )
    return len(compact) < 6 or compact.endswith(incomplete_endings)


def question_completion_delay(text: str) -> float:
    compact = _compact(text).lower()
    if looks_incomplete(text):
        return INCOMPLETE_DELAY_SECONDS
    if text.rstrip().endswith(("?", "？")):
        return COMPLETE_DELAY_SECONDS
    if any(marker in compact for marker in ("什么", "为什么", "怎么", "如何", "哪些", "多少", "能否", "是否")):
        return COMPLETE_DELAY_SECONDS
    if compact.endswith(("吗", "呢", "么", "是什么", "有哪些", "有什么", "怎么样")):
        return COMPLETE_DELAY_SECONDS
    return AMBIGUOUS_DELAY_SECONDS


def merge_transcript_parts(previous: str, current: str) -> str:
    left = previous.strip()
    right = current.strip()
    if not left:
        return right
    if not right:
        return left

    left_compact = re.sub(r"\s+", "", left).lower()
    right_compact = re.sub(r"\s+", "", right).lower()
    if right_compact.startswith(left_compact):
        return right
    if left_compact.startswith(right_compact):
        return left

    left_clean = left.rstrip("。.!！?？")
    right_clean = right.lstrip("，,。.!！?？")
    max_overlap = min(len(left_clean), len(right_clean))
    for size in range(max_overlap, 0, -1):
        if left_clean[-size:].lower() == right_clean[:size].lower():
            return f"{left_clean}{right_clean[size:]}"

    left_last = left_clean[-1:]
    right_first = right_clean[:1]
    both_ascii = bool(
        left_last
        and right_first
        and left_last.isascii()
        and right_first.isascii()
        and left_last.isalnum()
        and right_first.isalnum()
    )
    return f"{left_clean}{' ' if both_ascii else ''}{right_clean}"


class QuestionTurnBuffer:
    """Merge ASR-final fragments and commit exactly once after adaptive quiet time."""

    def __init__(
        self,
        on_commit: Callable[[str], None],
        *,
        complete_delay: float = COMPLETE_DELAY_SECONDS,
        ambiguous_delay: float = AMBIGUOUS_DELAY_SECONDS,
        incomplete_delay: float = INCOMPLETE_DELAY_SECONDS,
        prioritize_first_fragment: bool = False,
        first_fragment_delay: float = FIRST_FRAGMENT_DELAY_SECONDS,
    ) -> None:
        self._on_commit = on_commit
        self._complete_delay = complete_delay
        self._ambiguous_delay = ambiguous_delay
        self._incomplete_delay = incomplete_delay
        self._prioritize_first_fragment = prioritize_first_fragment
        self._first_fragment_delay = first_fragment_delay
        self._condition = threading.Condition(threading.RLock())
        self._pending = ""
        self._deadline: float | None = None
        self._closed = False
        self._thread: threading.Thread | None = None

    @property
    def pending_text(self) -> str:
        with self._condition:
            return self._pending

    def start(self) -> None:
        with self._condition:
            if self._thread and self._thread.is_alive():
                return
            self._closed = False
            self._thread = threading.Thread(
                target=self._dispatch_loop,
                name="question-turn-buffer",
                daemon=True,
            )
            self._thread.start()

    def add_final(self, text: str) -> str:
        value = text.strip()
        if not value:
            return self.pending_text
        with self._condition:
            if self._closed:
                return ""
            if is_filler_fragment(value):
                if self._pending:
                    self._deadline = time.monotonic() + self._incomplete_delay
                    self._condition.notify_all()
                return self._pending

            is_first_fragment = not self._pending
            self._pending = merge_transcript_parts(self._pending, value)
            delay = self._completion_delay(self._pending)
            if (
                self._prioritize_first_fragment
                and is_first_fragment
                and not looks_incomplete(self._pending)
            ):
                delay = min(delay, self._first_fragment_delay)
            self._deadline = time.monotonic() + delay
            self._condition.notify_all()
            return self._pending

    def note_speech_started(self) -> bool:
        with self._condition:
            if self._closed or not self._pending:
                return False
            self._deadline = None
            self._condition.notify_all()
            return True

    def note_speech_stopped(self) -> bool:
        """Resume the pending-final timer after a speech restart ends.

        A server VAD ``speech_started`` event deliberately pauses dispatch so
        the next final can be merged.  Providers occasionally finish that
        segment with an empty final (or no final at all); without this matching
        resume hook the previous question would remain pending forever.
        """

        with self._condition:
            if self._closed or not self._pending:
                return False
            self._deadline = time.monotonic() + self._completion_delay(self._pending)
            self._condition.notify_all()
            return True

    def preview_with_partial(self, partial: str) -> str:
        self.note_speech_started()
        with self._condition:
            return merge_transcript_parts(self._pending, partial)

    def flush(self) -> None:
        text = ""
        with self._condition:
            if self._pending:
                text = self._pending
                self._pending = ""
                self._deadline = None
                self._condition.notify_all()
        if text:
            self._on_commit(text)

    def discard_pending(self) -> str:
        """Drop an incomplete turn when its audio session can no longer continue."""
        with self._condition:
            text = self._pending
            self._pending = ""
            self._deadline = None
            self._condition.notify_all()
            return text

    def close(self, *, flush: bool = True) -> None:
        text = ""
        thread: threading.Thread | None
        with self._condition:
            if self._closed:
                return
            self._closed = True
            if flush and self._pending:
                text = self._pending
            self._pending = ""
            self._deadline = None
            thread = self._thread
            self._condition.notify_all()
        if text:
            self._on_commit(text)
        if thread and thread is not threading.current_thread():
            thread.join(timeout=1)

    def _dispatch_loop(self) -> None:
        while True:
            text = ""
            with self._condition:
                while not self._closed:
                    if not self._pending or self._deadline is None:
                        self._condition.wait()
                        continue
                    remaining = self._deadline - time.monotonic()
                    if remaining > 0:
                        self._condition.wait(timeout=remaining)
                        continue
                    text = self._pending
                    self._pending = ""
                    self._deadline = None
                    break
                if self._closed:
                    return
            if text:
                self._on_commit(text)

    def _completion_delay(self, text: str) -> float:
        delay = question_completion_delay(text)
        if delay == COMPLETE_DELAY_SECONDS:
            return self._complete_delay
        if delay == INCOMPLETE_DELAY_SECONDS:
            return self._incomplete_delay
        return self._ambiguous_delay
