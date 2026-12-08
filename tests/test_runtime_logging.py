import logging
from pathlib import Path
import shutil
import uuid

import pytest

from interview_assistant.runtime_logging import configure_runtime_logging, redact_log_text


@pytest.fixture
def log_test_directory(monkeypatch: pytest.MonkeyPatch) -> Path:
    path = Path(".test-tmp") / f"logging-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    monkeypatch.setenv("INTERVIEW_ASSISTANT_LOG_DIR", str(path.resolve()))
    try:
        yield path
    finally:
        for logger_name in list(logging.Logger.manager.loggerDict):
            if not logger_name.startswith("runtime-logging-test-"):
                continue
            logger = logging.getLogger(logger_name)
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)
        shutil.rmtree(path, ignore_errors=True)


def unique_logger() -> logging.Logger:
    logger = logging.getLogger(f"runtime-logging-test-{uuid.uuid4().hex}")
    logger.propagate = False
    return logger


def test_runtime_logging_is_idempotent_and_redacts_secrets(
    log_test_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deepseek_secret = "sk-deepseek-secret-123456"
    bailian_secret = "sk-bailian-secret-654321"
    model_value = "private-model-name"
    endpoint_value = "https://private-endpoint.example"
    monkeypatch.setenv("DEEPSEEK_API_KEY", deepseek_secret)
    monkeypatch.setenv("DEEPSEEK_MODEL", model_value)
    monkeypatch.setenv("BAILIAN_API_KEY", bailian_secret)
    monkeypatch.setenv("BAILIAN_WEBSOCKET_URL", endpoint_value)
    logger = unique_logger()

    first_path = configure_runtime_logging(logger=logger, max_bytes=4096, backup_count=1)
    second_path = configure_runtime_logging(logger=logger, max_bytes=4096, backup_count=1)
    logger.warning(
        "request failed Authorization: Bearer %s api_key=%s model=%s endpoint=%s",
        deepseek_secret,
        bailian_secret,
        model_value,
        endpoint_value,
    )
    for handler in logger.handlers:
        handler.flush()

    assert first_path == second_path == log_test_directory.resolve() / "app.log"
    assert len(logger.handlers) == 1
    rendered = first_path.read_text(encoding="utf-8")
    assert deepseek_secret not in rendered
    assert bailian_secret not in rendered
    assert model_value not in rendered
    assert endpoint_value not in rendered
    assert "Bearer ***" in rendered
    assert "api_key=***" in rendered


def test_runtime_logging_silently_degrades_when_log_root_is_a_file(
    log_test_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unavailable = log_test_directory / "not-a-directory"
    unavailable.write_text("occupied", encoding="utf-8")
    monkeypatch.setenv("INTERVIEW_ASSISTANT_LOG_DIR", str(unavailable))

    assert configure_runtime_logging(logger=unique_logger()) is None


def test_standalone_redaction_handles_common_credential_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("BAILIAN_API_KEY", raising=False)

    rendered = redact_log_text(
        "Authorization=token-value; access_token=another-value; sk-abcdefghijklmnop"
    )

    assert "token-value" not in rendered
    assert "another-value" not in rendered
    assert "sk-abcdefghijklmnop" not in rendered
