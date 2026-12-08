import ctypes
import sys
from uuid import uuid4

import pytest

from interview_assistant.overlay_channel import OverlayStateChannel, is_overlay_running


def test_named_channel_shares_snapshot_between_independent_handles() -> None:
    name = f"Local\\WorkspaceRuntimeTest-{uuid4().hex}"
    writer = OverlayStateChannel(name=name, size=64 * 1024)
    reader = OverlayStateChannel(name=name, size=64 * 1024)
    try:
        snapshot = {
            "listener_status": "DeepSeek 正在生成答案…",
            "history": [{"id": 1, "question": "什么是 BM25？", "answer": "文本排序算法"}],
            "updated_at": 123.0,
        }
        writer.write(snapshot)

        assert reader.read() == snapshot
    finally:
        reader.close()
        writer.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named mutex API")
def test_overlay_running_detects_named_mutex_owner() -> None:
    name = f"Local\\WorkspacePanelTest-{uuid4().hex}"
    assert is_overlay_running(name) is False

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel32.CreateMutexW(None, False, name)
    try:
        assert handle
        assert is_overlay_running(name) is True
    finally:
        if handle:
            kernel32.CloseHandle(handle)
