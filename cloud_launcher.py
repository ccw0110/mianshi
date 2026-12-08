from __future__ import annotations

import argparse
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.request import ProxyHandler, build_opener
import webbrowser


def portable_root() -> Path:
    """Return the writable directory next to the portable executable."""

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def bundled_root() -> Path:
    """Return the read-only directory containing bundled application files."""

    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def configure_runtime(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    os.chdir(root)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["INTERVIEW_ASSISTANT_ENV_PATH"] = str(root / ".env")
    os.environ["INTERVIEW_ASSISTANT_LOG_DIR"] = str(root / "logs")
    os.environ["INTERVIEW_ASSISTANT_PORTABLE_ROOT"] = str(root)
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass


def port_is_available(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def streamlit_is_healthy(port: int) -> bool:
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(
            f"http://127.0.0.1:{port}/_stcore/health", timeout=0.6
        ) as response:
            return response.status == 200 and response.read(32).strip().lower() == b"ok"
    except OSError:
        return False


def wait_and_open(port: int, timeout_seconds: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if streamlit_is_healthy(port):
            webbrowser.open(f"http://localhost:{port}", new=2)
            return
        time.sleep(0.2)


def run_overlay() -> int:
    from overlay import main as overlay_main

    return int(overlay_main() or 0)


def launch_overlay_process() -> subprocess.Popen | None:
    try:
        command = (
            [sys.executable, "--overlay"]
            if getattr(sys, "frozen", False)
            else [sys.executable, str(Path(__file__).resolve()), "--overlay"]
        )
        process = subprocess.Popen(
            command,
            cwd=portable_root(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            close_fds=True,
        )
        time.sleep(0.35)
        return None if process.poll() is not None else process
    except OSError:
        return None


def run_streamlit(port: int) -> int:
    app_path = bundled_root() / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(f"Missing bundled application: {app_path}")

    from streamlit.web import cli as streamlit_cli

    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        f"--server.port={port}",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--global.developmentMode=false",
        "--browser.gatherUsageStats=false",
    ]
    return int(streamlit_cli.main() or 0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Portable cloud interview assistant")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = build_parser().parse_args(argv)
    if not 1 <= args.port <= 65535:
        print("启动失败：端口必须在 1 到 65535 之间。")
        return 2

    root = portable_root()
    configure_runtime(root)
    if args.overlay:
        return run_overlay()

    if not port_is_available(args.port):
        if streamlit_is_healthy(args.port):
            if not args.no_browser:
                webbrowser.open(f"http://localhost:{args.port}", new=2)
            print(f"服务已经在运行：http://localhost:{args.port}")
            return 0
        print(f"启动失败：端口 {args.port} 已被其他程序占用。")
        return 2

    overlay_process = None if args.no_overlay else launch_overlay_process()
    if not args.no_browser:
        threading.Thread(
            target=wait_and_open,
            args=(args.port,),
            name="open-browser",
            daemon=True,
        ).start()

    try:
        return run_streamlit(args.port)
    except Exception as exc:
        print(f"启动失败：{type(exc).__name__}: {exc}")
        return 1
    finally:
        if overlay_process is not None and overlay_process.poll() is None:
            overlay_process.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
