from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import httpx
from streamlit.testing.v1 import AppTest

from interview_assistant.config import DOMAIN_PROFILES, AnswerStyle, DeepSeekConfig
from interview_assistant.deepseek import DeepSeekClient


ROOT = Path(__file__).resolve().parents[1]


def test_cloud_asr_import_does_not_touch_removed_native_packages() -> None:
    blocked = (
        "soundcard",
        "scipy",
        "faster_whisper",
        "webrtcvad",
        "interview_assistant.audio",
        "interview_assistant.transcriber",
    )
    code = f"""
import builtins
original_import = builtins.__import__
blocked = {blocked!r}
def guarded_import(name, *args, **kwargs):
    if any(name == item or name.startswith(item + '.') for item in blocked):
        raise AssertionError('removed local ASR import: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import interview_assistant.bailian
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_cloud_dependencies_and_bundle_exclude_local_asr_stack() -> None:
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    spec = (ROOT / "cloud_portable.spec").read_text(encoding="utf-8").lower()

    for package in ("faster-whisper", "soundcard", "scipy", "webrtcvad"):
        assert package not in requirements
    for package in ("faster_whisper", "ctranslate2", "soundcard", "scipy", "webrtcvad"):
        assert f'"{package}"' in spec
    assert "websockets>=15" in requirements


def test_portable_launcher_disables_streamlit_development_mode() -> None:
    launcher = (ROOT / "cloud_launcher.py").read_text(encoding="utf-8")

    assert '"--global.developmentMode=false"' in launcher


def test_controller_ui_only_offers_bailian_browser_capture() -> None:
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)

    assert not app.exception
    labels = [widget.label for widget in app.text_input]
    all_text = "\n".join(
        [item.value for item in app.markdown]
        + [item.value for item in app.caption]
        + labels
    )
    assert "百炼 API Key" in labels
    assert "本地 Whisper" not in all_text
    assert "本地转写模型" not in all_text
    assert "刷新音频设备" not in [button.label for button in app.button]
    start = next(button for button in app.button if button.label == "开始监听")
    assert start.disabled is False
    assert app.chat_input[0].placeholder.startswith("输入问题后按 Enter 发送")
    assert "生成答案" not in [button.label for button in app.button]


def test_microphone_source_uses_one_manual_capture_button_without_overlay_action() -> None:
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)

    source = next(radio for radio in app.radio if radio.label == "音频来源")
    source.set_value("麦克风").run(timeout=30)

    assert not app.exception
    labels = [button.label for button in app.button]
    assert "▶ 开始收音" in labels
    assert "开始监听" not in labels
    assert "停止" not in labels
    assert "打开桌面悬浮窗" not in labels
    all_text = "\n".join(
        [item.value for item in app.markdown]
        + [item.value for item in app.caption]
        + [item.value for item in app.info]
    )
    assert "空格开始/结束" in all_text
    assert "收音期间显示实时字幕" in all_text


def test_deepseek_streaming_sse_emits_incremental_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        payload = (
            'data: {"choices":[{"delta":{"content":"第一段"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{"content":"第二段"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=payload)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = DeepSeekClient(
        DeepSeekConfig(api_key="test-key", model="test-model"),
        http_client=http,
    )
    deltas: list[str] = []

    answer = client.answer(
        "什么是 RAG？",
        AnswerStyle(),
        [],
        on_delta=deltas.append,
    )

    assert answer == "第一段第二段"
    assert deltas == ["第一段", "第二段"]


def test_default_ai_domain_keeps_core_asr_terms() -> None:
    hotwords = DOMAIN_PROFILES["AI / 大模型"]["hotwords"]

    assert "RAG" in hotwords
    assert "LangGraph" in hotwords
    assert "Embedding" in hotwords
    assert "Tool" in hotwords
    assert "=" not in hotwords
