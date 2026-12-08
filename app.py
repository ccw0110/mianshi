from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

from interview_assistant.asr_hotwords import build_asr_hotwords
from interview_assistant.bailian import (
    BAILIAN_REALTIME_MODEL,
    BAILIAN_REALTIME_URL,
    BailianRealtimeAudioService,
)
from interview_assistant.browser_audio import BrowserAudioBridge
from interview_assistant.config import (
    AnswerStyle,
    DeepSeekConfig,
    DOMAIN_PROFILES,
    STYLE_PROMPTS,
    domain_hotwords,
)
from interview_assistant.deepseek import classify_question, looks_like_interview_prompt
from interview_assistant.env_settings import save_env_values
from interview_assistant.knowledge import KnowledgeBase, extract_text
from interview_assistant.overlay_channel import OverlayStateChannel, is_overlay_running
from interview_assistant.overlay_model import (
    FAILED_ANSWER_NOTICE,
    selected_snapshot_item,
    snapshot_navigation_items,
)
from interview_assistant.pipeline import InterviewPipeline
from interview_assistant.runtime_logging import configure_runtime_logging
from interview_assistant.shared_state import SharedInterviewState, is_remote_client_address
from interview_assistant.topic_summary import (
    document_sources,
    escape_markdown_label,
    indexable_documents,
    project_topic_summaries,
)


configure_runtime_logging(filename="app.log")
st.set_page_config(page_title="Workspace Console", layout="wide")


def initialize_state() -> None:
    defaults = {
        "history": [],
        "answer_sequence": 0,
        "selected_answer_id": None,
        "follow_latest": True,
        "pipeline": None,
        "pipeline_signature": None,
        "listener": None,
        "listener_status": "未启动",
        "live_transcript": "",
        "draft_question": "",
        "draft_answer": "",
        "draft_corrections": [],
        "draft_origin": "asr",
        "draft_turn_id": "",
        "draft_revision": 0,
        "draft_revision_of": None,
        "deepseek_api_key": os.getenv("DEEPSEEK_API_KEY", ""),
        "env_notice": "",
        "bailian_api_key": os.getenv("BAILIAN_API_KEY", ""),
        "bailian_websocket_url": os.getenv("BAILIAN_WEBSOCKET_URL", BAILIAN_REALTIME_URL),
        "bailian_model": os.getenv("BAILIAN_MODEL", BAILIAN_REALTIME_MODEL),
        "cloud_audio_consent": True,
        "browser_capture_token": "",
        "audio_source": "电脑扬声器",
        "audio_source_previous": "电脑扬声器",
        "mic_capture_requested": False,
        "style_preset": "真诚口语化",
        "domain_preset": "AI / 大模型",
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "model": os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Give answers created by an older app version stable cursor IDs.
    existing_ids = [item.get("id", 0) for item in st.session_state.history]
    st.session_state.answer_sequence = max(
        st.session_state.answer_sequence,
        max(existing_ids, default=0),
    )
    for item in reversed(st.session_state.history):
        if "id" not in item:
            st.session_state.answer_sequence += 1
            item["id"] = st.session_state.answer_sequence


def initialize_viewer_state() -> None:
    defaults = {
        "history": [],
        "answer_sequence": 0,
        "selected_answer_id": None,
        "follow_latest": True,
        "listener_status": "等待主电脑开始面试",
        "live_transcript": "",
        "draft_question": "",
        "draft_answer": "",
        "draft_corrections": [],
        "draft_origin": "asr",
        "draft_turn_id": "",
        "draft_revision": 0,
        "draft_revision_of": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def persist_env_settings() -> None:
    try:
        save_env_values(
            {
                "DEEPSEEK_API_KEY": st.session_state.get("deepseek_api_key", ""),
                "DEEPSEEK_BASE_URL": st.session_state.get("base_url", ""),
                "DEEPSEEK_MODEL": st.session_state.get("model", ""),
                "BAILIAN_API_KEY": st.session_state.get("bailian_api_key", ""),
                "BAILIAN_WEBSOCKET_URL": st.session_state.get("bailian_websocket_url", ""),
                "BAILIAN_MODEL": st.session_state.get("bailian_model", ""),
            }
        )
        st.session_state.env_notice = "连接参数已明文保存到项目根目录 .env"
    except Exception as exc:
        st.session_state.env_notice = f"写入 .env 失败：{exc}"


def navigable_ids() -> list:
    return [item["id"] for item in snapshot_navigation_items(session_snapshot_values())]


def navigate_answer(offset: int) -> None:
    ids = navigable_ids()
    if not ids:
        return
    current = st.session_state.selected_answer_id
    try:
        index = ids.index(current)
    except ValueError:
        index = 0
    st.session_state.selected_answer_id = ids[max(0, min(len(ids) - 1, index + offset))]
    st.session_state.follow_latest = False


def select_answer(answer_id) -> None:
    st.session_state.selected_answer_id = answer_id
    st.session_state.follow_latest = False


def select_mobile_answer(answer_id) -> None:
    st.session_state.selected_answer_id = answer_id
    ids = navigable_ids()
    st.session_state.follow_latest = bool(ids and answer_id == ids[0])


def follow_latest_answer() -> None:
    ids = navigable_ids()
    if ids:
        st.session_state.selected_answer_id = ids[0]
    st.session_state.follow_latest = True


def install_cursor_keyboard_shortcuts() -> None:
    """Bind global cursor keys in the top-level Streamlit document."""
    st.html(
        """
        <script>
        (() => {
          try {
            const hostWindow = window;
            const doc = document;
            const handlerName = "__interviewAssistantCursorKeys";

            if (hostWindow[handlerName]) {
              doc.removeEventListener("keydown", hostWindow[handlerName], true);
            }

            const controls = {
              ArrowUp: ["cursor_newer", "↑"],
              ArrowDown: ["cursor_older", "↓"],
              ArrowRight: ["cursor_latest", "→"],
            };
            const isEditing = (target) => {
              if (!target || !target.closest) return false;
              return Boolean(target.closest(
                "input, textarea, select, [contenteditable='true'], [role='textbox']"
              ));
            };
            const findButton = (key, label) => {
              const keyed = doc.querySelector(`.st-key-${key} button`);
              if (keyed) return keyed;
              return Array.from(doc.querySelectorAll("button")).find(
                (button) => button.textContent.trim() === label
              );
            };

            const handler = (event) => {
              const control = controls[event.key];
              if (!control || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
              if (isEditing(event.target)) return;
              const button = findButton(control[0], control[1]);
              if (!button || button.disabled) return;
              event.preventDefault();
              event.stopPropagation();
              button.click();
            };

            hostWindow[handlerName] = handler;
            doc.addEventListener("keydown", handler, true);
            doc.documentElement.dataset.interviewCursorKeys = "ready";
          } catch (error) {
            console.error("面试助手方向键绑定失败", error);
          }
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def install_microphone_capture_controller(stream_url: str, desired: bool) -> None:
    """Run microphone capture in the top-level controller page.

    The controller lives on ``window`` so ordinary Streamlit reruns don't tear
    down a live microphone segment. Only 16 kHz mono PCM and small control
    messages are sent to the process-local browser bridge.
    """

    config = json.dumps(
        {"streamUrl": stream_url, "desired": bool(desired)},
        ensure_ascii=False,
    )
    st.html(
        f"""
        <script>
        (() => {{
          const config = {config};
          const controllerKey = "__interviewAssistantMicrophone";
          const handlerKey = "__interviewAssistantMicrophoneSpace";
          const doc = document;

          const createController = (streamUrl) => {{
            const state = {{
              streamUrl,
              desired: false,
              recording: false,
              socket: null,
              connectPromise: null,
              stream: null,
              context: null,
              processor: null,
              reconnectTimer: null,
            }};

            state.sendControl = (action, message = "") => {{
              if (state.socket?.readyState !== WebSocket.OPEN) return;
              state.socket.send(JSON.stringify({{ action, message }}));
            }};

            state.connect = () => {{
              if (state.socket?.readyState === WebSocket.OPEN) return Promise.resolve();
              if (state.connectPromise) return state.connectPromise;
              state.connectPromise = new Promise((resolve, reject) => {{
                const socket = new WebSocket(state.streamUrl);
                state.socket = socket;
                let opened = false;
                socket.addEventListener("open", () => {{
                  opened = true;
                  state.connectPromise = null;
                  resolve();
                }}, {{ once: true }});
                socket.addEventListener("error", () => {{
                  if (!opened) {{
                    state.connectPromise = null;
                    reject(new Error("无法连接本机音频服务"));
                  }}
                }}, {{ once: true }});
                socket.addEventListener("close", () => {{
                  if (state.socket === socket) state.socket = null;
                  state.connectPromise = null;
                  if (state.desired && !state.reconnectTimer) {{
                    state.reconnectTimer = setTimeout(() => {{
                      state.reconnectTimer = null;
                      void state.connect().then(() => {{
                        if (state.recording) state.sendControl("segment_start");
                      }}).catch(() => {{}});
                    }}, 500);
                  }}
                }});
              }});
              return state.connectPromise;
            }};

            state.releaseMedia = async () => {{
              state.processor?.disconnect();
              state.stream?.getTracks().forEach((track) => track.stop());
              if (state.context && state.context.state !== "closed") {{
                try {{ await state.context.close(); }} catch (_) {{}}
              }}
              state.processor = null;
              state.stream = null;
              state.context = null;
            }};

            state.start = async () => {{
              state.desired = true;
              if (state.recording) return;
              try {{
                await state.connect();
                if (!navigator.mediaDevices?.getUserMedia) {{
                  throw new Error("当前地址没有麦克风权限，请在主电脑使用 localhost 打开");
                }}
                const stream = await navigator.mediaDevices.getUserMedia({{
                  video: false,
                  audio: {{
                    channelCount: 1,
                    sampleRate: 16000,
                    echoCancellation: false,
                    noiseSuppression: true,
                    autoGainControl: true,
                  }},
                }});
                if (!state.desired) {{
                  stream.getTracks().forEach((track) => track.stop());
                  return;
                }}
                const context = new AudioContext({{ sampleRate: 16000 }});
                const workletCode = `class InterviewMicProcessor extends AudioWorkletProcessor {{
                  constructor() {{ super(); this.pending = new Float32Array(1024); this.offset = 0; }}
                  process(inputs) {{
                    const channels = inputs[0]; if (!channels || !channels.length) return true;
                    for (let frame = 0; frame < channels[0].length; frame += 1) {{
                      let mixed = 0; for (const channel of channels) mixed += channel[frame] || 0;
                      this.pending[this.offset++] = mixed / channels.length;
                      if (this.offset === this.pending.length) {{
                        const done = this.pending; this.port.postMessage(done.buffer, [done.buffer]);
                        this.pending = new Float32Array(1024); this.offset = 0;
                      }}
                    }}
                    return true;
                  }}
                }} registerProcessor("interview-mic-processor", InterviewMicProcessor);`;
                const workletUrl = URL.createObjectURL(new Blob([workletCode], {{ type: "text/javascript" }}));
                await context.audioWorklet.addModule(workletUrl);
                URL.revokeObjectURL(workletUrl);
                const source = context.createMediaStreamSource(stream);
                const processor = new AudioWorkletNode(context, "interview-mic-processor");
                const silentGain = context.createGain(); silentGain.gain.value = 0;
                source.connect(processor).connect(silentGain).connect(context.destination);
                state.stream = stream;
                state.context = context;
                state.processor = processor;
                state.recording = true;
                state.sendControl("segment_start");
                processor.port.onmessage = (event) => {{
                  if (!state.recording || state.socket?.readyState !== WebSocket.OPEN) return;
                  if (state.socket.bufferedAmount > 64 * 1024) return;
                  const samples = new Float32Array(event.data);
                  const pcm = new Int16Array(samples.length);
                  for (let index = 0; index < samples.length; index += 1) {{
                    const value = Math.max(-1, Math.min(1, samples[index]));
                    pcm[index] = value < 0 ? value * 0x8000 : value * 0x7fff;
                  }}
                  state.socket.send(pcm.buffer);
                }};
                stream.getAudioTracks()[0]?.addEventListener("ended", () => {{
                  if (state.recording) void state.stop();
                }});
                await context.resume();
              }} catch (error) {{
                const message = error instanceof Error ? error.message : "无法使用麦克风";
                state.sendControl("capture_error", message);
                state.desired = false;
                state.recording = false;
                await state.releaseMedia();
                // Bring Streamlit's one-button state back to ▶ after a denied
                // permission or missing device instead of leaving a false ⏸.
                setTimeout(() => {{
                  const button = doc.querySelector(".st-key-mic_capture_toggle button");
                  if (button && button.textContent.includes("⏸")) button.click();
                }}, 0);
              }}
            }};

            state.stop = async () => {{
              state.desired = false;
              if (!state.recording) return;
              state.recording = false;
              await state.releaseMedia();
              if (state.socket?.readyState === WebSocket.OPEN) {{
                // A short PCM silence tail makes server VAD finalize the last
                // words even when the interviewer stops exactly with the click.
                for (let index = 0; index < 12; index += 1) {{
                  state.socket.send(new Int16Array(1024).buffer);
                }}
                state.sendControl("segment_end");
              }}
            }};

            state.shutdown = async () => {{
              await state.stop();
              if (state.reconnectTimer) clearTimeout(state.reconnectTimer);
              state.reconnectTimer = null;
              state.socket?.close(1000, "microphone controller replaced");
              state.socket = null;
            }};
            return state;
          }};

          let controller = window[controllerKey];
          if (controller && controller.streamUrl !== config.streamUrl) {{
            void controller.shutdown();
            controller = null;
          }}
          if (!controller) {{
            controller = createController(config.streamUrl);
            window[controllerKey] = controller;
          }}
          if (config.desired) void controller.start();
          else void controller.stop();

          if (window[handlerKey]) doc.removeEventListener("keydown", window[handlerKey], true);
          const handler = (event) => {{
            if (event.code !== "Space" || event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
            const target = event.target;
            if (target?.closest?.("input, textarea, select, [contenteditable='true'], [role='textbox']")) return;
            const button = doc.querySelector(".st-key-mic_capture_toggle button");
            if (!button || button.disabled) return;
            event.preventDefault();
            event.stopPropagation();
            button.click();
          }};
          window[handlerKey] = handler;
          doc.addEventListener("keydown", handler, true);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def install_microphone_keyboard_shortcut() -> None:
    """Let Space start the first microphone segment as well as end later ones."""

    st.html(
        """
        <script>
        (() => {
          const handlerKey = "__interviewAssistantMicrophoneSpace";
          const doc = document;
          if (window[handlerKey]) doc.removeEventListener("keydown", window[handlerKey], true);
          const handler = (event) => {
            if (event.code !== "Space" || event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
            const target = event.target;
            if (target?.closest?.("input, textarea, select, [contenteditable='true'], [role='textbox']")) return;
            const button = doc.querySelector(".st-key-mic_capture_toggle button");
            if (!button || button.disabled) return;
            event.preventDefault();
            event.stopPropagation();
            button.click();
          };
          window[handlerKey] = handler;
          doc.addEventListener("keydown", handler, true);
          doc.documentElement.dataset.interviewMicSpace = "ready";
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


@st.cache_resource
def get_shared_interview_state() -> SharedInterviewState:
    try:
        overlay_channel = OverlayStateChannel()
    except OSError:
        overlay_channel = None
    return SharedInterviewState(overlay_channel=overlay_channel)


def launch_desktop_overlay() -> None:
    """Open the optional desktop answer window without touching the interview pipeline."""
    if getattr(sys, "frozen", False):
        subprocess.Popen(
            [sys.executable, "--overlay"],
            cwd=Path(sys.executable).resolve().parent,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            close_fds=True,
        )
        return
    project_root = Path(__file__).resolve().parent
    executable = Path(sys.executable)
    pythonw = executable.with_name("pythonw.exe")
    if pythonw.exists():
        executable = pythonw
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [str(executable), str(project_root / "overlay.py")],
        cwd=project_root,
        creationflags=creation_flags,
        close_fds=True,
    )


def is_remote_viewer() -> bool:
    if st.query_params.get("view") == "1":
        return True
    try:
        address = st.context.ip_address
    except Exception:
        address = None
    return is_remote_client_address(address)


def import_legacy_interview_snapshot() -> None:
    get_shared_interview_state().import_seed_if_pristine(session_snapshot_values())


def session_snapshot_values() -> dict:
    return dict(
        history=st.session_state.history,
        answer_sequence=st.session_state.answer_sequence,
        listener_status=st.session_state.listener_status,
        live_transcript=st.session_state.live_transcript,
        draft_question=st.session_state.draft_question,
        draft_answer=st.session_state.draft_answer,
        draft_corrections=st.session_state.draft_corrections,
        draft_origin=st.session_state.draft_origin,
        draft_turn_id=st.session_state.draft_turn_id,
        draft_revision=st.session_state.draft_revision,
        draft_revision_of=st.session_state.draft_revision_of,
    )


def apply_interview_snapshot(snapshot: dict) -> None:
    defaults = {
        "history": [],
        "answer_sequence": 0,
        "listener_status": "等待主电脑开始面试",
        "live_transcript": "",
        "draft_question": "",
        "draft_answer": "",
        "draft_corrections": [],
        "draft_origin": "asr",
        "draft_turn_id": "",
        "draft_revision": 0,
        "draft_revision_of": None,
    }
    for key, default in defaults.items():
        st.session_state[key] = snapshot.get(key, default)
    ids = navigable_ids()
    if st.session_state.follow_latest:
        st.session_state.selected_answer_id = ids[0] if ids else None
    elif st.session_state.selected_answer_id not in ids:
        st.session_state.selected_answer_id = ids[0] if ids else None


def render_listener_status() -> None:
    status = st.session_state.listener_status
    if any(word in status for word in ("加载", "识别", "生成", "收集", "收音", "确认", "捕获", "合并", "更新")):
        st.warning(f"⏳ {status}")
    elif "错误" in status:
        st.error(f"⚠️ {status}")
    elif "监听" in status:
        st.success(f"● {status}")
    else:
        st.info(f"状态：{status}")


def question_source_label(origin: str) -> str:
    return "手动提问" if origin == "manual" else "面试官"


def question_route_label(question: str, sources=None) -> str:
    labels = {
        "definition": "技术概念",
        "comparison": "技术对比",
        "coding": "代码 / 算法",
        "system_design": "系统设计",
        "candidate_profile": "个人 / HR",
        "behavioral_hr": "行为面试",
        "multi_project": "多项目比较",
        "experience": "项目 / 经历",
        "general": "综合技术",
    }
    mode = classify_question(question)
    label = labels.get(mode, "综合问题")
    if sources is None:
        return "正在结合上下文" if mode == "general" else label
    if mode == "general" and sources:
        # General-looking short questions can still be project follow-ups. A
        # source is attached here only after the pipeline actually supplied a
        # project/candidate context reference, so label the executed route
        # rather than the stateless wording classification.
        return "项目 / 经历 · 已调用候选人资料"
    if sources:
        return f"{label} · 已调用候选人资料"
    if mode in {"candidate_profile", "behavioral_hr", "multi_project", "experience"}:
        return f"{label} · 结合现有信息回答"
    return f"{label} · 通用知识回答"


def render_answer_cursor(
    empty_message: str = "等待主电脑识别问题，生成的答案会显示在这里。",
) -> None:
    install_cursor_keyboard_shortcuts()
    snapshot = session_snapshot_values()
    rows = snapshot_navigation_items(snapshot)
    ids = [item["id"] for item in rows]
    if not ids:
        st.info(empty_message)
        return

    if st.session_state.selected_answer_id not in ids:
        st.session_state.selected_answer_id = ids[0]

    cursor_col, content_col = st.columns([0.32, 0.68], gap="medium")
    with cursor_col:
        if st.session_state.follow_latest:
            st.caption("问题游标 · 最新在上 · → 跟随中")
        else:
            st.caption("问题游标 · 最新在上 · 已暂停（→ 恢复）")

        newer_col, latest_col, older_col = st.columns(3, gap="small")
        with newer_col:
            st.button(
                "↑",
                key="cursor_newer",
                help="较新一题；同时暂停跟随",
                use_container_width=True,
                on_click=navigate_answer,
                args=(-1,),
            )
        with latest_col:
            st.button(
                "→",
                key="cursor_latest",
                help="回到最新问题并继续跟随",
                use_container_width=True,
                on_click=follow_latest_answer,
            )
        with older_col:
            st.button(
                "↓",
                key="cursor_older",
                help="更早一题；同时暂停跟随",
                use_container_width=True,
                on_click=navigate_answer,
                args=(1,),
            )

        with st.container(height=560, border=True):
            for row in rows:
                answer_id = row["id"]
                selected = st.session_state.selected_answer_id == answer_id
                if answer_id == "draft":
                    base = f"生成中｜{row['question'][:22]}"
                    button_key = "cursor_draft"
                else:
                    state_marker = "更新中 · " if row.get("revising") else ""
                    failure_marker = "⚠ " if row.get("failed") else ""
                    base = f"{state_marker}{failure_marker}Q{answer_id}｜{row['question'][:22]}"
                    button_key = f"cursor_item_{answer_id}"
                label = f"▶ 当前 · {base}" if selected else base
                st.button(
                    label,
                    key=button_key,
                    type="primary" if selected else "secondary",
                    use_container_width=True,
                    on_click=select_answer,
                    args=(answer_id,),
                )

    with content_col:
        selected_id = st.session_state.selected_answer_id
        cursor_position = ids.index(selected_id) + 1
        st.caption(f"游标 {cursor_position}/{len(ids)} · 第 1 条为最新问题")

        item = selected_snapshot_item(snapshot, selected_id)
        if selected_id == "draft" and item is not None:
            with st.container(border=True):
                st.caption(
                    "正在流式生成 · "
                    + question_source_label(str(item.get("origin") or "asr"))
                )
                st.write(item["question"])
                st.caption("题型：" + question_route_label(item["question"]))
                if st.session_state.draft_corrections:
                    st.caption(
                        "术语纠正："
                        + "；".join(
                            f"{wrong} → {correct}" for wrong, correct in st.session_state.draft_corrections
                        )
                    )
                if item["answer"]:
                    st.markdown(item["answer"] + " ▌")
                else:
                    st.write("正在等待 DeepSeek 返回第一个字…")
            return

        if item is None:
            return
        with st.container(border=True):
            if item.get("revising"):
                st.caption(f"Q{item['id']} · 已合并面试官补充，正在更新同一条答案")
            else:
                st.caption(
                    f"Q{item['id']} · {item['time']} · "
                    + question_source_label(str(item.get("origin") or "asr"))
                )
            st.write(item["question"])
            st.caption(
                "题型："
                + question_route_label(item["question"], item.get("sources") or [])
            )
            if item.get("corrections"):
                st.caption(
                    "术语纠正："
                    + "；".join(f"{wrong} → {correct}" for wrong, correct in item["corrections"])
                )
            st.markdown(item["answer"] + (" ▌" if item.get("revising") and st.session_state.draft_answer else ""))
            if item.get("failed"):
                st.caption(FAILED_ANSWER_NOTICE)
            if item["sources"]:
                st.caption("参考资料：" + "、".join(item["sources"]))


def render_mobile_viewer() -> None:
    st.html(
        """
        <style>
        [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {
          display: none !important;
        }
        .block-container {
          max-width: 920px !important;
          padding-top: .65rem !important;
          padding-bottom: 1rem !important;
        }
        [data-testid="stAlert"] {
          padding: .55rem .75rem !important;
        }
        .st-key-mobile_status_bar {
          position: sticky !important;
          top: .25rem !important;
          z-index: 20 !important;
        }
        .st-key-mobile_question_list button {
          min-height: 2.45rem !important;
          justify-content: flex-start !important;
          text-align: left !important;
        }
        @media (max-width: 700px) {
          .block-container {
            width: 100% !important;
            padding: .4rem .65rem .8rem !important;
          }
          h3 { font-size: 1.18rem !important; margin: .1rem 0 .45rem !important; }
          .stMarkdown p { line-height: 1.72 !important; }
          [data-testid="stVerticalBlock"] { gap: .55rem !important; }
        }
        </style>
        """
    )
    st.markdown("### 面试答案")
    status = st.session_state.listener_status
    status_icon = "⏳" if any(word in status for word in ("识别", "生成", "加载", "捕获", "合并", "更新")) else "●"
    with st.container(key="mobile_status_bar"):
        st.info(f"{status_icon} {status}")
    snapshot = session_snapshot_values()
    rows = snapshot_navigation_items(snapshot)
    ids = [item["id"] for item in rows]
    if not ids:
        st.caption("等待主电脑识别问题…")
        return

    selected_id = st.session_state.selected_answer_id
    if selected_id not in ids:
        selected_id = ids[0]
        st.session_state.selected_answer_id = selected_id

    def question_label(answer_id, selected: bool) -> str:
        row = next(item for item in rows if item["id"] == answer_id)
        if answer_id == "draft":
            base = f"生成中｜{row['question'][:20]}"
            return f"▶ 当前 · {base}" if selected else base
        state_marker = "更新中 · " if row.get("revising") else ""
        failure_marker = "⚠ " if row.get("failed") else ""
        base = f"{state_marker}{failure_marker}Q{answer_id}｜{row['question'][:20]}"
        return f"▶ 当前 · {base}" if selected else base

    cursor_position = ids.index(selected_id) + 1
    with st.popover(
        f"问题列表 · {cursor_position}/{len(ids)}",
        icon=":material/list_alt:",
        use_container_width=True,
        key="mobile_question_menu",
    ):
        st.caption("最新问题在上，点击后立即切换答案")
        with st.container(key="mobile_question_list"):
            for answer_id in ids:
                selected = answer_id == selected_id
                st.button(
                    question_label(answer_id, selected),
                    key=f"mobile_question_{answer_id}",
                    type="primary" if selected else "secondary",
                    use_container_width=True,
                    on_click=select_mobile_answer,
                    args=(answer_id,),
                )

    selected_id = st.session_state.selected_answer_id

    item = selected_snapshot_item(snapshot, selected_id)
    if selected_id == "draft" and item is not None:
        st.caption("正在生成")
        st.markdown(f"**{item['question']}**")
        st.caption("题型：" + question_route_label(item["question"]))
        if item["answer"]:
            st.markdown(item["answer"] + " ▌")
        else:
            st.caption("正在等待答案…")
        return

    if item is None:
        return
    if item.get("revising"):
        st.caption("已合并面试官补充，正在更新同一条答案")
    st.markdown(f"**{item['question']}**")
    st.caption(
        "题型："
        + question_route_label(item["question"], item.get("sources") or [])
    )
    st.markdown(item["answer"] + (" ▌" if item.get("revising") and st.session_state.draft_answer else ""))
    if item.get("failed"):
        st.caption(FAILED_ANSWER_NOTICE)


@st.cache_resource
def get_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase(Path("data") / "knowledge_index.json")


@st.cache_resource
def get_browser_audio_bridge() -> BrowserAudioBridge:
    return BrowserAudioBridge()


def current_style() -> AnswerStyle:
    selected_domain = st.session_state.domain_preset
    domain = (
        st.session_state.custom_domain.strip() or "自定义专业领域"
        if selected_domain == "自定义"
        else selected_domain
    )
    return AnswerStyle(
        preset=st.session_state.style_preset,
        target_seconds=st.session_state.target_seconds,
        custom_instruction=st.session_state.custom_instruction.strip(),
        language=st.session_state.answer_language,
        domain=domain,
    )


def current_config() -> DeepSeekConfig:
    return DeepSeekConfig(
        api_key=st.session_state.deepseek_api_key.strip(),
        base_url=st.session_state.base_url.strip(),
        model=st.session_state.model.strip(),
    )


def build_pipeline(reset: bool = False) -> InterviewPipeline:
    config = current_config()
    style = current_style()
    knowledge_base = get_knowledge_base()
    signature = (config, style, id(knowledge_base))
    if reset or st.session_state.pipeline is None or st.session_state.pipeline_signature != signature:
        previous = st.session_state.pipeline
        if previous is not None:
            previous.close()
        st.session_state.pipeline = InterviewPipeline(config, style, knowledge_base)
        st.session_state.pipeline_signature = signature
    return st.session_state.pipeline


def start_audio_listener(*, capture_mode: str, question_gate: bool) -> BailianRealtimeAudioService:
    """Validate shared settings and start one process-owned ASR listener."""

    if not st.session_state.deepseek_api_key.strip():
        raise ValueError("请先在左侧填写 DeepSeek API Key")
    if not st.session_state.bailian_api_key.strip():
        raise ValueError("请先在左侧填写百炼 API Key")
    if not st.session_state.bailian_websocket_url.strip():
        raise ValueError("请先在左侧填写 WebSocket URL")
    if not st.session_state.bailian_model.strip():
        raise ValueError("请先在左侧填写实时识别模型")
    if not st.session_state.cloud_audio_consent:
        raise ValueError("请先确认同意将音频发送到阿里云百炼")

    pipeline = build_pipeline(reset=True)
    knowledge_base = get_knowledge_base()
    hotwords = build_asr_hotwords(
        domain_hotwords(current_style().domain),
        st.session_state.custom_terms,
        getattr(knowledge_base, "project_topics", ()),
    )
    language_code = {"中文": "zh", "英文": "en", "中英双语": None}[
        st.session_state.answer_language
    ]
    bridge = get_browser_audio_bridge()
    token = bridge.new_token()
    st.session_state.browser_capture_token = token
    service = BailianRealtimeAudioService(
        api_key=st.session_state.bailian_api_key,
        device_id="",
        is_loopback=False,
        answer=pipeline.answer,
        hotwords=hotwords,
        websocket_url=st.session_state.bailian_websocket_url,
        model=st.session_state.bailian_model,
        language=language_code,
        question_validator=(
            looks_like_interview_prompt
            if question_gate and capture_mode == "system"
            else None
        ),
        browser_bridge=bridge,
        browser_token=token,
        capture_mode=capture_mode,
    )
    st.session_state.listener = service
    st.session_state.listener_status = "正在启动"
    shared_state = get_shared_interview_state()
    shared_state.attach_listener(service, seed=session_snapshot_values())
    if not shared_state.start_attached_listener(service):
        raise RuntimeError("监听已被另一个主控页面替换，请使用当前正在运行的监听")
    return service


def invalidate_session_pipeline() -> None:
    """Release an idle session client after its knowledge configuration changes."""
    previous = st.session_state.pipeline
    st.session_state.pipeline = None
    st.session_state.pipeline_signature = None
    if previous is not None:
        try:
            previous.close()
        except Exception:
            # The discarded HTTP client must not turn a successful local index
            # update into a UI failure.
            pass


def _compact_labels(labels: tuple[str, ...], limit: int) -> str:
    shown = labels[:limit]
    text = "、".join(escape_markdown_label(label) for label in shown)
    remaining = len(labels) - len(shown)
    return f"{text}，另有 {remaining} 个" if remaining > 0 else text


def render_knowledge_index_summary(knowledge_base: KnowledgeBase) -> None:
    """Show enough index metadata to verify uploads without exposing content."""

    chunk_count = len(knowledge_base.chunks)
    if not chunk_count:
        st.caption("尚未建立索引。上传资料后点击“建立索引”。")
        return

    sources = document_sources(knowledge_base)
    topics = project_topic_summaries(knowledge_base)
    document_label = f"{len(sources)} 份资料" if sources else "资料来源待确认"
    topic_label = f"{len(topics)} 个项目话题" if topics else "未识别到项目话题"

    with st.expander(f"索引确认｜{document_label} · {topic_label}", expanded=True):
        if sources:
            st.caption(f"已索引：{_compact_labels(sources, 5)}")
        else:
            st.caption("索引已加载；旧版索引未保存来源文件名。")

        if not topics:
            st.caption("未识别出明确的项目话题；资料仍会参与通用简历检索。")
            return

        # A resume normally contains only a handful of projects.  Show the
        # source mapping for every topic so the user can actually verify that
        # a resume and its supplemental manuscript were normalized together.
        for topic in topics:
            safe_name = escape_markdown_label(topic.name)
            topic_heading = f"{topic.display_order}. {safe_name}"
            if topic.sources:
                source_text = _compact_labels(topic.sources, 3)
                st.markdown(
                    f"**{topic_heading}** ｜ {len(topic.sources)} 份资料：{source_text}"
                )
            else:
                st.markdown(f"**{topic_heading}** ｜ 来源未标注")
            if topic.aliases:
                aliases = _compact_labels(topic.aliases, 4)
                st.caption(f"已归一：{aliases} → {safe_name}")


if is_remote_viewer():
    initialize_viewer_state()

    @st.fragment(run_every=0.2)
    def lan_viewer_answers() -> None:
        snapshot = get_shared_interview_state().snapshot()
        apply_interview_snapshot(snapshot)
        render_mobile_viewer()

    lan_viewer_answers()
    st.stop()


initialize_state()
shared_state = get_shared_interview_state()
knowledge_base = get_knowledge_base()

st.title("🎧 面试助手")
st.caption("电脑声音实时转写 · 本地简历检索 · DeepSeek 生成可直接说出口的答案")

with st.sidebar:
    st.subheader("语音识别")
    st.caption("百炼实时 ASR｜电脑扬声器或麦克风")
    st.text_input(
        "WebSocket URL",
        key="bailian_websocket_url",
        placeholder=BAILIAN_REALTIME_URL,
        help="可填写不带 model 参数的地址；连接时会自动使用下方模型名补充或覆盖 model 参数。",
        on_change=persist_env_settings,
    )
    st.text_input(
        "实时识别模型",
        key="bailian_model",
        placeholder=BAILIAN_REALTIME_MODEL,
        on_change=persist_env_settings,
    )
    st.text_input(
        "百炼 API Key",
        type="password",
        key="bailian_api_key",
        placeholder="sk-...",
        on_change=persist_env_settings,
    )
    st.caption("音频会实时发送至阿里云百炼；简历仍由当前知识库与 DeepSeek 流程处理。")

    st.divider()
    st.subheader("DeepSeek")
    st.text_input(
        "API Key",
        type="password",
        key="deepseek_api_key",
        placeholder="sk-...",
        on_change=persist_env_settings,
    )
    st.text_input("接口地址", key="base_url", on_change=persist_env_settings)
    st.text_input("模型", key="model", on_change=persist_env_settings)
    if st.session_state.env_notice:
        st.caption(st.session_state.env_notice)
    else:
        st.caption("Key、URL 和模型均作为普通参数明文保存在项目根目录 .env。")

    st.divider()
    st.subheader("答题风格")
    st.selectbox("预设", list(STYLE_PROMPTS), key="style_preset")
    st.selectbox(
        "专业领域",
        list(DOMAIN_PROFILES),
        key="domain_preset",
        help="同时影响语音识别热词、知识检索提问方式和答案的专业角度。",
    )
    st.text_input(
        "自定义领域",
        key="custom_domain",
        placeholder="例如：网络安全、芯片设计、跨境电商",
        disabled=st.session_state.domain_preset != "自定义",
    )
    st.text_area(
        "专业术语与纠错",
        key="custom_terms",
        placeholder="例如：BM25 GraphRAG MyProject；也可写 BMR25=BM25",
        help="空格或逗号分隔术语；使用“错误词=正确词”可添加明确纠错规则。修改后需重新开始监听。",
        height=82,
    )
    st.select_slider("回答时长", options=[30, 45, 60, 90, 120], value=60, key="target_seconds", format_func=lambda value: f"约 {value} 秒")
    st.selectbox("语言", ["中文", "英文", "中英双语"], key="answer_language")
    st.text_area(
        "自定义要求",
        key="custom_instruction",
        placeholder="例如：突出后端经验；先澄清边界再回答；不要使用太多术语",
        height=100,
    )

    st.divider()
    st.subheader("简历知识库")
    uploaded_files = st.file_uploader(
        "上传简历/项目资料",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        disabled=shared_state.listener_running,
    )
    index_col, clear_col = st.columns(2)
    if index_col.button(
        "建立索引",
        use_container_width=True,
        disabled=not uploaded_files or shared_state.listener_running,
    ):
        try:
            with st.spinner("正在提取资料、归一项目并建立索引…"):
                documents = [
                    (item.name, extract_text(item.name, item.getvalue()))
                    for item in uploaded_files
                ]
                empty = [name for name, text in documents if not text.strip()]
                usable_documents = indexable_documents(documents)
                count = knowledge_base.replace_documents(
                    usable_documents
                )
                invalidate_session_pipeline()
            if empty:
                st.warning(f"未提取到文本：{', '.join(empty)}。扫描版 PDF 请先做 OCR。")
            topics = project_topic_summaries(knowledge_base)
            st.success(f"索引建立完成：{count} 个知识片段，{len(topics)} 个项目话题")
        except Exception as exc:
            st.error(str(exc))
    if clear_col.button(
        "清空",
        use_container_width=True,
        disabled=not knowledge_base.chunks or shared_state.listener_running,
    ):
        knowledge_base.clear()
        invalidate_session_pipeline()
        st.success("知识库已清空")
    render_knowledge_index_summary(knowledge_base)
    if knowledge_base.chunks:
        st.caption(f"共 {len(knowledge_base.chunks)} 个片段；索引仅保存在本机 data 目录。")
    if knowledge_base.load_error:
        st.warning(knowledge_base.load_error)
    if shared_state.listener_running:
        st.caption("监听期间已锁定知识库，停止监听后可重新建立或清空索引。")


settings_col, overlay_status_col = st.columns([0.52, 0.48], gap="large")

with settings_col:
    st.subheader("监听设置")
    listener = shared_state.listener or st.session_state.listener
    st.session_state.listener = listener
    is_running = bool(listener and listener.running)
    active_mode = getattr(listener, "capture_mode", "system") if listener else ""
    if st.session_state.mic_capture_requested and not (
        is_running and active_mode == "microphone"
    ):
        st.session_state.mic_capture_requested = False

    audio_source = st.radio(
        "音频来源",
        ["电脑扬声器", "麦克风"],
        horizontal=True,
        key="audio_source",
        disabled=st.session_state.mic_capture_requested,
        help="电脑扬声器用于线上会议；麦克风用于电话面试，由你手动划定每一道问题。",
    )
    if audio_source != st.session_state.audio_source_previous:
        st.session_state.audio_source_previous = audio_source
        st.session_state.mic_capture_requested = False
        if is_running:
            shared_state.stop_listener(status="已切换音频来源")
            st.session_state.listener_status = "已切换音频来源"
        is_running = False
        active_mode = ""

    st.checkbox(
        "我已知悉并同意将本次音频发送到阿里云百炼",
        key="cloud_audio_consent",
    )

    if audio_source == "电脑扬声器":
        st.caption("连续监听电脑声音；采集方式和现有问题合并逻辑保持不变。")
        question_gate = st.checkbox(
            "只处理面试问题",
            value=False,
            help="开启后会忽略不像问题、技术提问或面试指令的环境谈话；实时面试建议保持关闭，避免漏掉简短问法。",
        )
        st.info(
            "Qwen Realtime ASR 持续接收 16k PCM，服务端 VAD 自动断句。"
        )
        current_running = is_running and active_mode == "system"
        start_col, stop_col = st.columns(2)
        if start_col.button(
            "开始监听",
            type="primary",
            use_container_width=True,
            disabled=current_running,
        ):
            try:
                start_audio_listener(capture_mode="system", question_gate=question_gate)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if stop_col.button("停止", use_container_width=True, disabled=not current_running):
            shared_state.stop_listener()
            st.session_state.listener_status = "正在停止"

        if (
            isinstance(listener, BailianRealtimeAudioService)
            and active_mode == "system"
            and listener.capture_url
            and listener.running
        ):
            st.link_button(
                "打开系统音频采集页",
                listener.capture_url,
                type="primary",
                use_container_width=True,
                help="将在新页面中选择整个屏幕并开启系统音频共享。",
            )
            st.caption("保持采集页打开；画面不会上传，只有系统音频会发送到百炼。")
        st.caption("实时答案可在网页与独立桌面悬浮窗之间切换。")
    else:
        st.caption("电话面试模式：面试官开始说话时启动，确认说完后结束。")
        st.info("收音期间显示实时字幕；结束前不会提交问题或生成答案。")
        current_running = is_running and active_mode == "microphone"
        capturing = bool(st.session_state.mic_capture_requested and current_running)
        mic_label = "⏸ 结束并识别" if capturing else "▶ 开始收音"
        if st.button(
            mic_label,
            key="mic_capture_toggle",
            type="primary",
            use_container_width=True,
        ):
            try:
                if capturing:
                    st.session_state.mic_capture_requested = False
                    st.session_state.listener_status = "收音已结束，正在确认最终字幕…"
                else:
                    if not current_running:
                        listener = start_audio_listener(
                            capture_mode="microphone",
                            question_gate=False,
                        )
                    st.session_state.mic_capture_requested = True
                st.rerun()
            except Exception as exc:
                st.session_state.mic_capture_requested = False
                st.error(str(exc))
        install_microphone_keyboard_shortcut()
        st.caption("快捷键：空格开始/结束；输入框中按空格不会触发。")
        if current_running and isinstance(listener, BailianRealtimeAudioService):
            install_microphone_capture_controller(
                get_browser_audio_bridge().stream_url(listener.browser_token),
                st.session_state.mic_capture_requested,
            )

    st.caption("请只在已获得对方同意、且符合当地法律与面试规则时录音或转写。")

    st.divider()
    st.subheader("手动提问")
    manual_question = st.chat_input(
        "输入问题后按 Enter 发送（Shift+Enter 换行）",
        key="manual_question_input",
    )
    if manual_question:
        try:
            question = manual_question.strip()
            if shared_state.listener_running:
                shared_state.submit_manual_question(question)
                st.success("手动问题已加入队列，将在当前答案完成后按顺序生成。")
            else:
                with st.spinner("正在检索简历并生成答案…"):
                    answer, sources = build_pipeline().answer(question)
                shared_state.record_answer(
                    {
                        "question": question,
                        "answer": answer,
                        "sources": sources,
                        "origin": "manual",
                    }
                )
                apply_interview_snapshot(shared_state.snapshot())
        except Exception as exc:
            st.error(str(exc))


with overlay_status_col:
    @st.fragment(run_every=0.2)
    def live_answers() -> None:
        snapshot = shared_state.snapshot()
        if (
            shared_state.listener is None
            and st.session_state.answer_sequence > snapshot["answer_sequence"]
        ):
            # Preserve answers injected by an older session/test before the
            # process-owned state becomes authoritative.
            import_legacy_interview_snapshot()
            snapshot = shared_state.snapshot()
        apply_interview_snapshot(snapshot)

        microphone_mode = st.session_state.audio_source == "麦克风"
        # Phone interviews use the ordinary web answer view even when the
        # optional desktop overlay process happens to be running.
        overlay_active = is_overlay_running() and not microphone_mode
        st.subheader("桌面悬浮窗" if overlay_active else "实时答案")
        render_listener_status()
        if st.session_state.live_transcript:
            transcript_label = "实时字幕（尚未提交）" if microphone_mode else "实时转写"
            st.caption(f"{transcript_label}：{st.session_state.live_transcript}")

        if overlay_active:
            st.info("答案正在桌面悬浮窗显示。点击小窗右上角 ×，答案会自动回到网页。")
            st.caption("悬浮窗快捷键：↑ 较新一题 · ↓ 更早一题 · → 回到最新并继续跟随")
            st.caption("主控网页可以最小化；浏览器系统音频采集页仍需保持打开。")
            return

        if not microphone_mode:
            if st.button("打开桌面悬浮窗", type="primary", use_container_width=True):
                try:
                    launch_desktop_overlay()
                    st.success("正在打开悬浮窗…")
                except OSError as exc:
                    st.error(f"悬浮窗启动失败：{exc}")
        render_answer_cursor(
            "开始监听，或在左侧手动输入一道题。生成的答案会显示在这里。"
        )

    live_answers()
