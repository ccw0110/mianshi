import ctypes
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from interview_assistant.overlay_channel import OVERLAY_MUTEX_NAME


APP_PATH = Path(__file__).parents[1] / "app.py"


def test_controller_restores_web_answer_when_overlay_is_closed() -> None:
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.session_state.history = [
        {"id": 2, "time": "10:02", "question": "最新问题", "answer": "答案二", "sources": []},
        {"id": 1, "time": "10:01", "question": "前一道问题", "answer": "答案一", "sources": []},
    ]
    app.session_state.answer_sequence = 2
    app.session_state.selected_answer_id = 2
    app.session_state.follow_latest = True
    app.run(timeout=20)

    assert not app.exception
    assert app.session_state.selected_answer_id == 2
    assert app.session_state.follow_latest is True
    labels = [button.label for button in app.button]
    assert "打开桌面悬浮窗" in labels
    assert "↑" in labels
    assert "↓" in labels
    assert "→" in labels
    assert any(markdown.value == "答案二" for markdown in app.markdown)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named mutex API")
def test_controller_hides_web_answer_while_overlay_is_running() -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel32.CreateMutexW(None, False, OVERLAY_MUTEX_NAME)
    try:
        assert handle
        app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        assert not app.exception
        labels = [button.label for button in app.button]
        assert "打开桌面悬浮窗" not in labels
        assert any(header.value == "桌面悬浮窗" for header in app.subheader)
    finally:
        if handle:
            kernel32.CloseHandle(handle)
