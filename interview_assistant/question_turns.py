from __future__ import annotations

import inspect
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from .question_buffer import looks_incomplete, merge_transcript_parts


LATE_SUPPLEMENT_WINDOW_SECONDS = 7.0

_EXPLICIT_SWITCH_MARKERS = (
    "换个问题",
    "下一个问题",
    "另外一个问题",
    "再问一个",
    "接下来问",
    "另一个项目",
    "下一个项目",
)

_SWITCH_CONTROL = re.compile(
    r"^(?:好(?:的)?[，,\s]*)?(?:"
    r"换个问题|下一个问题|另外一个问题|再问一个|"
    r"接下来(?:再)?问"
    r")(?:吧|啊|呢)?[，,。.!！：:\s]*(?P<rest>.*)$"
)

_CANCEL_CONTROL = re.compile(
    r"^(?:好(?:的)?[，,\s]*)?(?:"
    r"(?:这(?:个|道)?题|这个问题)?(?:先)?(?:跳过|略过|不说了|先不说|"
    r"不用回答了?|先放一下)|停一下"
    r")(?:吧|啊|呢)?[，,。.!！\s]*(?P<rest>.*)$"
)

_CORRECTION_PAIR = re.compile(
    r"^(?:(?:不对|等等|等一下|我说错了|刚才说错了|"
    r"更正一下|纠正一下)[，,\s]*)?"
    r"不是(?:问|说)?(?P<old>[^，,。.!！?？]{1,32})[，,\s]*"
    r"(?:(?:我)?(?:说|问)的)?(?:应该)?是"
    r"(?P<new>[^，,。.!！?？]{1,32})(?P<tail>[，,。.!！?？].*)?$",
    re.IGNORECASE,
)

_CORRECTION_VALUE = re.compile(
    r"^(?:(?:不对|等等|等一下|我说错了|刚才说错了|"
    r"更正一下|纠正一下)[，,\s]*)"
    r"(?:(?:我)?(?:说|问)的)?(?:应该)?(?:是|改成|改为)"
    r"(?P<new>.+)$",
    re.IGNORECASE,
)

_SUPPLEMENT_PREFIX = re.compile(
    r"^(?:"
    r"以及|还有(?:就是|一个|一点|个)?|并且|而且|同时|包括|再加上|"
    r"补充(?:一下)?|接着|然后(?:呢)?|另外(?:就是|还有)?|"
    r"也就是说|具体(?:来说)?|和|或|但(?:是)?|所以"
    r")"
)

_INDEPENDENT_QUESTION_PREFIX = re.compile(
    r"^(?:你)?(?:什么|为什么|为何|为啥|怎么|如何|哪些|多少|是否|能否|"
    r"请(?:你)?(?:介绍|说|讲)|介绍一下|说说|讲讲)"
)

_DISCOURSE_NEW_QUESTION_PREFIX = re.compile(
    r"^(?:然后|另外|接着|那么|那)(?:再)?(?:你)?(?:为什么|为何|为啥|怎么|如何|"
    r"什么|哪些|多少|是否|能否|可不可以|请(?:你)?(?:介绍|说|讲))"
)

def _looks_like_independent_question(text: str) -> bool:
    compact = _compact(text)
    if _INDEPENDENT_QUESTION_PREFIX.match(compact) or _DISCOURSE_NEW_QUESTION_PREFIX.match(
        compact
    ):
        return True
    # A named subject followed by a complete interrogative is also clearly a
    # new question (for example ``Redis 是什么``). Predicate tails such as
    # ``解决什么业务问题`` deliberately do not match this pattern.
    return bool(
        re.match(
            r"^.{2,24}(?:是什么|为什么|怎么实现|如何实现|有哪些|"
            r"有什么区别|有什么作用)(?:吗|呢|么)?$",
            compact,
        )
    )


def _compact(text: str) -> str:
    return re.sub(r"[\s，,。.!！?？：:；;、…]+", "", text).lower()


def _overlap_size(left: str, right: str) -> int:
    previous = _compact(left)
    current = _compact(right)
    for size in range(min(len(previous), len(current)), 1, -1):
        if previous[-size:] == current[:size]:
            return size
    return 0


def _control_intent(text: str) -> tuple[str, str] | None:
    """Return an explicit interviewer control and any following real prompt."""

    for intent, pattern in (("cancel", _CANCEL_CONTROL), ("switch", _SWITCH_CONTROL)):
        match = pattern.match(text.strip())
        if match:
            return intent, match.group("rest").strip()
    return None


def _replace_case_insensitive(text: str, old: str, new: str) -> tuple[str, bool]:
    replaced, count = re.subn(re.escape(old), new, text, count=1, flags=re.IGNORECASE)
    return replaced, bool(count)


def _apply_explicit_correction(previous: str, current: str) -> str | None:
    """Apply common spoken corrections to the prior full question.

    Keeping the prior predicate is important for utterances such as
    ``不是 Redis，我说的是 Kafka``: appending that fragment would leave
    both subjects in the model prompt, whereas replacing Redis preserves the
    actual question the interviewer intended.
    """

    pair = _CORRECTION_PAIR.match(current.strip())
    if pair:
        old = pair.group("old").strip()
        new = pair.group("new").strip()
        if not old or not new:
            return None
        corrected, replaced = _replace_case_insensitive(previous, old, new)
        if not replaced:
            # ASR may insert/remove spaces inside an English product name.
            compact_old = re.sub(r"\s+", "", old)
            token_pattern = r"\s*".join(map(re.escape, compact_old))
            corrected, count = re.subn(
                token_pattern,
                new,
                previous,
                count=1,
                flags=re.IGNORECASE,
            )
            replaced = bool(count)
        if not replaced:
            corrected = f"{previous.rstrip('。.!！?？')}（更正：{new}）"
        tail = (pair.group("tail") or "").strip("，,。. ")
        if tail:
            corrected = f"{corrected.rstrip('。.!！?？')}，{tail}"
        return corrected

    value = _CORRECTION_VALUE.match(current.strip())
    if not value:
        return None
    new = value.group("new").strip("，,。. ")
    if not new:
        return None
    # With no explicit old value, replace the last technical ASCII token when
    # one exists; otherwise retain the original wording and attach a clear
    # correction instead of guessing which Chinese noun was wrong.
    tokens = list(re.finditer(r"[A-Za-z][A-Za-z0-9_.+#-]*", previous))
    if tokens:
        token = tokens[-1]
        return f"{previous[:token.start()]}{new}{previous[token.end():]}"
    return f"{previous.rstrip('。.!！?？')}（更正：{new}）"


def is_late_question_supplement(previous: str, current: str) -> bool:
    """Conservatively identify a fragment that completes one logical question.

    A nearby standalone follow-up such as ``为什么不用 set？`` must remain a
    new question.  We merge only syntactically unfinished first fragments,
    cumulative/overlapping ASR finals, and fragments with an explicit
    connective such as ``以及`` or ``还有``.
    """

    old = previous.strip()
    new = current.strip()
    old_compact = _compact(old)
    new_compact = _compact(new)
    if not old_compact or not new_compact or old_compact == new_compact:
        return False
    if any(marker in new_compact for marker in _EXPLICIT_SWITCH_MARKERS):
        return False

    # Some providers repeat the accumulated sentence in the next final event.
    if new_compact.startswith(old_compact) and len(new_compact) > len(old_compact):
        return True

    if _looks_like_independent_question(new):
        return False

    if looks_incomplete(old):
        return True

    if _overlap_size(old, new) >= 2:
        return True

    return bool(_SUPPLEMENT_PREFIX.match(new_compact))


@dataclass(frozen=True)
class QuestionDispatch:
    turn_id: str
    revision: int
    question: str
    intent: str = "question"
    supersedes_turn_id: str | None = None

    @property
    def is_revision(self) -> bool:
        return self.revision > 1

    @property
    def should_answer(self) -> bool:
        return bool(self.question.strip()) and self.intent not in {
            "cancel",
            "switch_only",
            "rejected",
            "rejected_switch",
        }


class LateQuestionMerger:
    """Assign stable turn IDs and merge only obvious, promptly arriving tails."""

    def __init__(self, window_seconds: float = LATE_SUPPLEMENT_WINDOW_SECONDS) -> None:
        self.window_seconds = max(0.0, float(window_seconds))
        self._lock = threading.RLock()
        self._latest: QuestionDispatch | None = None
        self._latest_at = 0.0
        self._revisions: dict[str, int] = {}

    def submit(
        self,
        question: str,
        *,
        arrived_at: float,
        validator: Callable[[str], bool] | None = None,
    ) -> QuestionDispatch | None:
        value = question.strip()
        if not value:
            return None
        with self._lock:
            previous = self._latest
            control = _control_intent(value)
            if control is not None:
                intent, remainder = control
                superseded = previous.turn_id if previous is not None else None
                self._latest = None
                self._latest_at = 0.0
                if not remainder:
                    return QuestionDispatch(
                        turn_id="",
                        revision=0,
                        question="",
                        intent="cancel" if intent == "cancel" else "switch_only",
                        supersedes_turn_id=superseded,
                    )
                # A control phrase followed by a prompt is an explicit new
                # turn, even if its wording resembles a supplement.
                dispatch = QuestionDispatch(
                    turn_id=uuid4().hex,
                    revision=1,
                    question=remainder,
                    intent="switch",
                    supersedes_turn_id=superseded,
                )
                if validator is not None and not validator(dispatch.question):
                    return QuestionDispatch(
                        turn_id="",
                        revision=0,
                        question=dispatch.question,
                        intent="rejected_switch",
                        supersedes_turn_id=superseded,
                    )
                self._latest = dispatch
                self._latest_at = arrived_at
                self._record_revision(dispatch)
                return dispatch

            if previous is not None:
                old_compact = _compact(previous.question)
                new_compact = _compact(value)
                if old_compact == new_compact:
                    return None
                within_window = (
                    0.0 <= arrived_at - self._latest_at <= self.window_seconds
                )
                corrected = (
                    _apply_explicit_correction(previous.question, value)
                    if within_window
                    else None
                )
                if corrected and _compact(corrected) != old_compact:
                    dispatch = QuestionDispatch(
                        turn_id=previous.turn_id,
                        revision=previous.revision + 1,
                        question=corrected,
                        intent="correction",
                        supersedes_turn_id=previous.turn_id,
                    )
                    if validator is not None and not validator(dispatch.question):
                        return QuestionDispatch(
                            turn_id=previous.turn_id,
                            revision=previous.revision,
                            question=dispatch.question,
                            intent="rejected",
                        )
                    self._latest = dispatch
                    self._latest_at = arrived_at
                    self._record_revision(dispatch)
                    return dispatch
                if within_window and is_late_question_supplement(
                    previous.question, value
                ):
                    merged = merge_transcript_parts(previous.question, value)
                    if _compact(merged) == old_compact:
                        return None
                    dispatch = QuestionDispatch(
                        turn_id=previous.turn_id,
                        revision=previous.revision + 1,
                        question=merged,
                        intent="revision",
                        supersedes_turn_id=previous.turn_id,
                    )
                    if validator is not None and not validator(dispatch.question):
                        return QuestionDispatch(
                            turn_id=previous.turn_id,
                            revision=previous.revision,
                            question=dispatch.question,
                            intent="rejected",
                        )
                    self._latest = dispatch
                    self._latest_at = arrived_at
                    self._record_revision(dispatch)
                    return dispatch

            dispatch = QuestionDispatch(
                turn_id=uuid4().hex,
                revision=1,
                question=value,
                supersedes_turn_id=previous.turn_id if previous is not None else None,
            )
            if validator is not None and not validator(dispatch.question):
                return QuestionDispatch(
                    turn_id=previous.turn_id if previous is not None else "",
                    revision=previous.revision if previous is not None else 0,
                    question=dispatch.question,
                    intent="rejected",
                )
            self._latest = dispatch
            self._latest_at = arrived_at
            self._record_revision(dispatch)
            return dispatch

    def _record_revision(self, dispatch: QuestionDispatch) -> None:
        if dispatch.turn_id:
            self._revisions[dispatch.turn_id] = dispatch.revision
        if len(self._revisions) > 256:
            self._revisions.pop(next(iter(self._revisions)))

    def latest_revision(self, turn_id: str) -> int:
        with self._lock:
            return self._revisions.get(turn_id, 0)

    def break_sequence(self) -> None:
        """Make the next ASR final start a new logical speech turn.

        Revision counters are retained so revisions which are already waiting
        in the answer queue can still be classified as current or stale.
        """

        with self._lock:
            self._latest = None
            self._latest_at = 0.0


def answer_accepts_turn_metadata(answer: Callable[..., Any]) -> bool:
    """Return whether a callback opts into revision-safe pipeline metadata."""

    try:
        parameters = inspect.signature(answer).parameters
    except (TypeError, ValueError):
        return False
    if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return True
    return "turn_id" in parameters and "revision" in parameters


def invoke_answer(
    answer: Callable[..., Any],
    question: str,
    *,
    on_delta: Callable[[str], None] | None,
    turn_id: str,
    revision: int,
    accepts_turn_metadata: bool,
) -> Any:
    kwargs: dict[str, Any] = {"on_delta": on_delta}
    if accepts_turn_metadata:
        kwargs.update(turn_id=turn_id, revision=revision)
    return answer(question, **kwargs)
