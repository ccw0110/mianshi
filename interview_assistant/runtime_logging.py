from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path
import re
import threading


DEFAULT_MAX_BYTES = 3 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 2
_HANDLER_MARKER = "_interview_assistant_runtime_file_handler"
_CONFIG_VALUE_NAMES = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "BAILIAN_API_KEY",
    "BAILIAN_WEBSOCKET_URL",
    "BAILIAN_MODEL",
)
_CONFIG_ASSIGNMENT = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token)\b(\s*[:=]\s*)([^\s,;]+)"
)
_AUTHORIZATION = re.compile(
    r"(?i)(\bauthorization\b\s*[:=]\s*)(?:(bearer)\s+)?([^\s,;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)(\bbearer\s+)([^\s,;]+)")
_KEY_SHAPE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_LOCK = threading.RLock()


def redact_log_text(value: object) -> str:
    text = str(value)
    configured_values = {
        os.environ.get(name, "").strip()
        for name in _CONFIG_VALUE_NAMES
        if os.environ.get(name, "").strip()
    }
    for configured_value in sorted(configured_values, key=len, reverse=True):
        text = text.replace(configured_value, "***")
    text = _AUTHORIZATION.sub(
        lambda match: match.group(1) + ("Bearer " if match.group(2) else "") + "***",
        text,
    )
    text = _BEARER_TOKEN.sub(r"\1***", text)
    text = _CONFIG_ASSIGNMENT.sub(r"\1\2***", text)
    return _KEY_SHAPE.sub("sk-***", text)


class RedactingFormatter(logging.Formatter):
    """Redact credentials after exceptions and arguments have been formatted."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_log_text(super().format(record))


def default_log_directory() -> Path:
    configured = os.environ.get("INTERVIEW_ASSISTANT_LOG_DIR", "").strip()
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[1] / "logs"


def configure_runtime_logging(
    *,
    logger: logging.Logger | None = None,
    filename: str = "app.log",
    level: int = logging.INFO,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
) -> Path | None:
    """Attach one local rotating handler, returning ``None`` on file errors.

    Configuration values are read only as redaction patterns and are never
    emitted by this function.
    """
    target = logger or logging.getLogger()
    with _LOCK:
        for handler in target.handlers:
            if getattr(handler, _HANDLER_MARKER, False):
                base_filename = getattr(handler, "baseFilename", "")
                return Path(base_filename) if base_filename else None

        try:
            log_directory = default_log_directory()
            log_directory.mkdir(parents=True, exist_ok=True)
            safe_filename = Path(filename).name or "app.log"
            log_path = log_directory / safe_filename
            handler = logging.handlers.RotatingFileHandler(
                log_path,
                maxBytes=max(1, int(max_bytes)),
                backupCount=max(0, int(backup_count)),
                encoding="utf-8",
                delay=True,
            )
            setattr(handler, _HANDLER_MARKER, True)
            handler.setLevel(level)
            handler.setFormatter(
                RedactingFormatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
            )
            target.addHandler(handler)
            if target.level == logging.NOTSET or target.level > level:
                target.setLevel(level)
            return log_path
        except (OSError, ValueError, TypeError):
            return None
