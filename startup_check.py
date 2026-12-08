from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import logging
import os
from pathlib import Path
import platform
import socket
import struct
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
import webbrowser


FINGERPRINT_SCHEMA = "interview-assistant-requirements-v1"
MINIMUM_PYTHON = (3, 10)
DEPENDENCY_IMPORTS = {
    "streamlit": "streamlit",
    "httpx": "httpx",
    "socksio": "socksio",
    "python-dotenv": "dotenv",
    "pypdf": "pypdf",
    "python-docx": "docx",
    "websockets": "websockets",
    "tkinter": "tkinter",
}
CORE_FILES = (
    "app.py",
    "overlay.py",
    "requirements.txt",
    ".streamlit/config.toml",
    "interview_assistant/__init__.py",
)
SECRET_NAMES = ("DEEPSEEK_API_KEY", "BAILIAN_API_KEY")
MODEL_NAMES = ("DEEPSEEK_MODEL", "BAILIAN_MODEL")
URL_RULES = {
    "DEEPSEEK_BASE_URL": {"http", "https"},
    "BAILIAN_WEBSOCKET_URL": {"ws", "wss"},
}


def requirements_fingerprint(
    requirements_path: Path,
    *,
    version: tuple[int, int] | None = None,
    machine: str | None = None,
) -> str:
    python_version = version or (sys.version_info.major, sys.version_info.minor)
    architecture = machine or platform.machine()
    digest = hashlib.sha256()
    digest.update(FINGERPRINT_SCHEMA.encode("ascii"))
    digest.update(f"|py={python_version[0]}.{python_version[1]}|arch={architecture}|".encode("utf-8"))
    digest.update(requirements_path.read_bytes())
    return digest.hexdigest()


def parse_env_file(path: Path) -> tuple[dict[str, str], list[int]]:
    values: dict[str, str] = {}
    malformed_lines: list[int] = []
    if not path.is_file():
        return values, malformed_lines

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            malformed_lines.append(line_number)
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "a").isalnum():
            malformed_lines.append(line_number)
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
    return values, malformed_lines


def is_placeholder_secret(value: str) -> bool:
    compact = value.strip().lower()
    if not compact:
        return True
    placeholders = (
        "your-key",
        "your-bailian-key",
        "sk-xxx",
        "changeme",
        "change-me",
        "replace-me",
        "placeholder",
    )
    return any(marker in compact for marker in placeholders)


def _valid_endpoint(value: str, allowed_schemes: set[str]) -> bool:
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in allowed_schemes and bool(parsed.netloc)


def check_config(project_root: Path) -> list[tuple[str, str]]:
    env_path = project_root / ".env"
    if not env_path.is_file():
        return [
            ("WARN", ".env is missing; copy .env.example or fill settings in the web page."),
        ]

    try:
        values, malformed = parse_env_file(env_path)
    except (OSError, UnicodeError):
        return [("WARN", ".env could not be read; no configuration values were printed.")]

    results: list[tuple[str, str]] = []
    if malformed:
        line_list = ", ".join(str(number) for number in malformed)
        results.append(("WARN", f".env has malformed line numbers: {line_list}."))

    missing_secrets = [name for name in SECRET_NAMES if is_placeholder_secret(values.get(name, ""))]
    if missing_secrets:
        results.append(
            (
                "WARN",
                "Missing or placeholder credentials: " + ", ".join(missing_secrets) + ". Values were not printed.",
            )
        )
    else:
        results.append(("OK", "Credential fields are present; values were not printed."))

    for name, schemes in URL_RULES.items():
        value = values.get(name, "").strip()
        if value and not _valid_endpoint(value, schemes):
            results.append(("WARN", f"{name} has an invalid URL format; its value was not printed."))
    empty_models = [name for name in MODEL_NAMES if name in values and not values[name].strip()]
    if empty_models:
        results.append(("WARN", "Empty model settings: " + ", ".join(empty_models) + "."))

    if not malformed and not any(level == "WARN" for level, _ in results):
        results.append(("OK", ".env syntax and endpoint formats look valid."))
    return results


def port_is_available(port: int, host: str = "0.0.0.0") -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def check_python() -> list[tuple[str, str]]:
    results: list[tuple[str, str]] = []
    if sys.version_info < MINIMUM_PYTHON:
        results.append(("ERROR", "Python 3.10 or newer is required."))
    else:
        results.append(("OK", f"Python {sys.version_info.major}.{sys.version_info.minor} is supported."))
    if struct.calcsize("P") * 8 != 64:
        results.append(("ERROR", "A 64-bit Python installation is required."))
    else:
        results.append(("OK", "Python architecture is 64-bit."))
    if sys.platform != "win32":
        results.append(("WARN", "This application is designed and tested for Windows."))
    return results


def check_core_files(project_root: Path) -> list[tuple[str, str]]:
    missing = [relative for relative in CORE_FILES if not (project_root / relative).is_file()]
    if missing:
        return [("ERROR", "Missing project files: " + ", ".join(missing) + ".")]
    return [("OK", "Required project files are present.")]


def check_requirement_versions(requirements_path: Path) -> list[tuple[str, str]]:
    try:
        try:
            from packaging.requirements import Requirement
        except ImportError:
            from pip._vendor.packaging.requirements import Requirement
    except ImportError:
        return [("WARN", "Installed version constraints could not be inspected.")]

    incompatible: list[str] = []
    try:
        lines = requirements_path.read_text(encoding="utf-8-sig").splitlines()
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            requirement = Requirement(line)
            if requirement.marker is not None and not requirement.marker.evaluate():
                continue
            try:
                installed = importlib.metadata.version(requirement.name)
            except importlib.metadata.PackageNotFoundError:
                incompatible.append(requirement.name)
                continue
            if requirement.specifier and installed not in requirement.specifier:
                incompatible.append(requirement.name)
    except (OSError, ValueError):
        return [("ERROR", "requirements.txt could not be parsed for installed-version checks.")]

    if incompatible:
        return [
            (
                "ERROR",
                "Installed versions do not satisfy requirements.txt: "
                + ", ".join(dict.fromkeys(incompatible))
                + ".",
            )
        ]
    return [("OK", "Installed versions satisfy requirements.txt.")]


def check_dependencies(project_root: Path) -> list[tuple[str, str]]:
    failed: list[str] = []
    for package_name, module_name in DEPENDENCY_IMPORTS.items():
        try:
            importlib.import_module(module_name)
        except Exception:
            failed.append(package_name)
    results: list[tuple[str, str]] = []
    if failed:
        results.append(("ERROR", "Missing or broken dependencies: " + ", ".join(failed) + "."))
        return results

    results.append(("OK", f"All {len(DEPENDENCY_IMPORTS)} dependency imports succeeded."))
    results.extend(check_requirement_versions(project_root / "requirements.txt"))
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "pip", "check"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        results.append(("WARN", "pip consistency check could not be completed."))
    else:
        if completed.returncode == 0:
            results.append(("OK", "Installed package dependencies are consistent."))
        else:
            results.append(("ERROR", "pip reports incompatible package dependencies; run start.bat to repair."))
    return results


def check_dependency_marker(project_root: Path) -> list[tuple[str, str]]:
    requirements_path = project_root / "requirements.txt"
    marker_path = project_root / ".venv" / ".requirements.sha256"
    if not requirements_path.is_file():
        return [("ERROR", "requirements.txt is missing.")]
    expected = requirements_fingerprint(requirements_path)
    try:
        recorded = marker_path.read_text(encoding="ascii").strip()
    except OSError:
        recorded = ""
    if recorded != expected:
        return [("WARN", "Dependency fingerprint is missing or outdated; start.bat will repair it.")]
    return [("OK", "Dependency fingerprint matches requirements.txt and this Python runtime.")]


def run_checks(project_root: Path, port: int, mode: str) -> list[tuple[str, str]]:
    results = check_python()
    if mode in {"startup", "diagnose"}:
        results.extend(check_core_files(project_root))
        results.extend(check_config(project_root))
        available = port_is_available(port)
        if available:
            results.append(("OK", f"TCP port {port} is available."))
        elif mode == "startup":
            results.append(
                (
                    "ERROR",
                    f"TCP port {port} is already in use. The assistant may already be running; no process was stopped.",
                )
            )
        else:
            results.append(
                (
                    "WARN",
                    f"TCP port {port} is in use. This is normal if the assistant is already running.",
                )
            )
    if mode in {"dependencies", "diagnose"}:
        results.extend(check_dependencies(project_root))
    if mode == "diagnose":
        results.extend(check_dependency_marker(project_root))
    return results


def wait_and_open(port: int, timeout_seconds: float) -> int:
    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with opener.open(health_url, timeout=0.5) as response:
                if response.status == 200 and response.read(32).strip().lower() == b"ok":
                    webbrowser.open(f"http://localhost:{port}", new=2)
                    return 0
        except OSError:
            pass
        time.sleep(0.2)
    return 1


def run_overlay(project_root: Path) -> int:
    try:
        os.chdir(project_root)
        sys.path.insert(0, str(project_root))
        from interview_assistant.runtime_logging import configure_runtime_logging

        configure_runtime_logging(filename="overlay.log")
        from overlay import main as overlay_main

        return int(overlay_main() or 0)
    except BaseException:
        logging.getLogger("overlay-startup").exception("Overlay process stopped unexpectedly")
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline startup checks for the interview assistant.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--mode", choices=("startup", "dependencies", "diagnose"), default="diagnose")
    parser.add_argument("--fingerprint", action="store_true")
    parser.add_argument("--wait-and-open", action="store_true")
    parser.add_argument("--run-overlay", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project_root = args.project_root.resolve()
    if args.fingerprint:
        try:
            print(requirements_fingerprint(project_root / "requirements.txt"))
        except OSError:
            return 2
        return 0
    if args.wait_and_open:
        return wait_and_open(args.port, max(1.0, args.timeout))
    if args.run_overlay:
        return run_overlay(project_root)
    if not 1 <= args.port <= 65535:
        print("[ERROR] Port must be between 1 and 65535.")
        return 2

    results = run_checks(project_root, args.port, args.mode)
    for level, message in results:
        print(f"[{level}] {message}")
    errors = sum(level == "ERROR" for level, _ in results)
    warnings = sum(level == "WARN" for level, _ in results)
    if errors:
        print(f"[ERROR] Preflight failed with {errors} error(s) and {warnings} warning(s).")
        return 2
    print(f"[OK] Preflight completed with {warnings} warning(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
