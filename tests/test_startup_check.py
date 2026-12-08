from pathlib import Path
import shutil
import socket
import uuid

import pytest

from startup_check import (
    DEPENDENCY_IMPORTS,
    check_config,
    is_placeholder_secret,
    parse_env_file,
    port_is_available,
    requirements_fingerprint,
    run_checks,
)


def test_proxy_fallback_dependency_is_part_of_startup_checks() -> None:
    assert DEPENDENCY_IMPORTS["socksio"] == "socksio"


def make_minimal_project(root: Path) -> None:
    for relative in (
        "app.py",
        "overlay.py",
        "requirements.txt",
        ".streamlit/config.toml",
        "interview_assistant/__init__.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


@pytest.fixture
def workspace_tmp_path() -> Path:
    path = Path(".test-tmp") / f"startup-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_requirements_fingerprint_tracks_file_python_and_architecture(workspace_tmp_path: Path) -> None:
    requirements = workspace_tmp_path / "requirements.txt"
    requirements.write_text("streamlit>=1\n", encoding="utf-8")

    original = requirements_fingerprint(requirements, version=(3, 12), machine="AMD64")
    assert original == requirements_fingerprint(requirements, version=(3, 12), machine="AMD64")
    assert original != requirements_fingerprint(requirements, version=(3, 11), machine="AMD64")
    assert original != requirements_fingerprint(requirements, version=(3, 12), machine="ARM64")

    requirements.write_text("streamlit>=1\nhttpx>=0.27\n", encoding="utf-8")
    assert original != requirements_fingerprint(requirements, version=(3, 12), machine="AMD64")


def test_env_parser_supports_quotes_and_reports_only_line_numbers(workspace_tmp_path: Path) -> None:
    env_path = workspace_tmp_path / ".env"
    env_path.write_text(
        "# comment\nexport DEEPSEEK_API_KEY='secret-one'\n"
        'BAILIAN_API_KEY="secret-two"\nmalformed-secret-line\n',
        encoding="utf-8",
    )

    values, malformed = parse_env_file(env_path)

    assert values["DEEPSEEK_API_KEY"] == "secret-one"
    assert values["BAILIAN_API_KEY"] == "secret-two"
    assert malformed == [4]


def test_config_diagnostics_never_echo_secret_values(workspace_tmp_path: Path) -> None:
    deepseek_secret = "sk-deepseek-sensitive-value"
    bailian_secret = "sk-bailian-sensitive-value"
    (workspace_tmp_path / ".env").write_text(
        "\n".join(
            (
                f"DEEPSEEK_API_KEY={deepseek_secret}",
                "DEEPSEEK_BASE_URL=not-a-url",
                f"BAILIAN_API_KEY={bailian_secret}",
                "BAILIAN_WEBSOCKET_URL=https://wrong-scheme.example",
            )
        ),
        encoding="utf-8",
    )

    rendered = "\n".join(message for _, message in check_config(workspace_tmp_path))

    assert deepseek_secret not in rendered
    assert bailian_secret not in rendered
    assert "DEEPSEEK_BASE_URL" in rendered
    assert "BAILIAN_WEBSOCKET_URL" in rendered


def test_placeholder_detection_accepts_real_keys() -> None:
    assert is_placeholder_secret("sk-your-key") is True
    assert is_placeholder_secret("sk-xxx") is True
    assert is_placeholder_secret("") is True
    assert is_placeholder_secret("sk-live-91fbd0a7") is False


def test_port_check_reports_an_active_listener_as_busy() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        assert port_is_available(port, "127.0.0.1") is False
    finally:
        listener.close()

    assert port_is_available(port, "127.0.0.1") is True


def test_startup_and_diagnose_assign_different_severity_to_busy_port(workspace_tmp_path: Path) -> None:
    make_minimal_project(workspace_tmp_path)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("0.0.0.0", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        startup = run_checks(workspace_tmp_path, port, "startup")
        diagnose = run_checks(workspace_tmp_path, port, "diagnose")
    finally:
        listener.close()

    assert any(level == "ERROR" and str(port) in message for level, message in startup)
    assert any(level == "WARN" and str(port) in message for level, message in diagnose)
    assert any("no process was stopped" in message.lower() for _, message in startup)
