from __future__ import annotations

import html
import json
import logging
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

from websockets.datastructures import Headers
from websockets.http11 import Request, Response
from websockets.sync.server import ServerConnection, serve


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CaptureRegistration:
    receive_pcm: Callable[[bytes], None]
    receive_control: Callable[[dict], None] | None = None
    connected: Callable[[], None] | None = None
    disconnected: Callable[[], None] | None = None


CAPTURE_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Media Session</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, "Microsoft YaHei", sans-serif; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #0e1117; color: #fafafa; }
    main { width: min(560px, calc(100vw - 40px)); padding: 28px; border: 1px solid #343a46; border-radius: 16px; background: #161b24; }
    h1 { margin: 0 0 10px; font-size: 24px; }
    p { color: #aab2c0; line-height: 1.65; }
    button { width: 100%; margin-top: 12px; padding: 13px 16px; border: 0; border-radius: 9px; color: white; font-size: 16px; font-weight: 650; cursor: pointer; background: #ff4b4b; }
    button.secondary { background: #303743; }
    button:disabled { opacity: .45; cursor: default; }
    #status { margin-top: 18px; padding: 12px 14px; border-radius: 9px; background: #202838; color: #8fc7ff; }
    .meter { height: 8px; margin-top: 14px; overflow: hidden; border-radius: 99px; background: #2b313d; }
    .meter span { display: block; width: 0; height: 100%; background: #47c98b; transition: width .08s linear; }
  </style>
</head>
<body>
<main>
  <h1>共享系统音频</h1>
  <p>点击后选择“整个屏幕”，并开启“共享系统音频”。采集页必须保持打开；画面不会上传，只有系统声音会发送到本机面试助手，再转发给百炼识别。</p>
  <button id="start">开始共享系统音频</button>
  <button id="stop" class="secondary" disabled>停止共享</button>
  <div id="status">等待开始</div>
  <div class="meter"><span id="level"></span></div>
</main>
<script>
const params = new URLSearchParams(location.search);
const token = params.get("token") || "";
const statusEl = document.querySelector("#status");
const levelEl = document.querySelector("#level");
const startButton = document.querySelector("#start");
const stopButton = document.querySelector("#stop");
let stream = null;
let socket = null;
let context = null;
let processor = null;
let reconnectTimer = null;
let reconnectAttempt = 0;
let shouldReconnect = false;

function setStatus(text) { statusEl.textContent = text; }
function rms(samples) {
  let sum = 0;
  for (const sample of samples) sum += sample * sample;
  return Math.sqrt(sum / Math.max(samples.length, 1));
}

async function stopCapture(message = "已停止共享") {
  shouldReconnect = false;
  if (reconnectTimer) clearTimeout(reconnectTimer);
  reconnectTimer = null;
  processor?.disconnect();
  stream?.getTracks().forEach(track => track.stop());
  if (context && context.state !== "closed") await context.close();
  const closingSocket = socket;
  stream = null; socket = null; context = null; processor = null;
  closingSocket?.close();
  startButton.disabled = false; stopButton.disabled = true;
  levelEl.style.width = "0";
  setStatus(message);
}

function scheduleBridgeReconnect() {
  if (!shouldReconnect || !stream || reconnectTimer) return;
  const delay = Math.min(3000, 300 * (2 ** Math.min(reconnectAttempt, 4)));
  reconnectAttempt += 1;
  setStatus(`本机采集桥连接中断，${Math.ceil(delay / 100) / 10} 秒后自动恢复…`);
  reconnectTimer = setTimeout(async () => {
    reconnectTimer = null;
    try {
      await connectBridge();
      setStatus("正在共享系统音频，可返回面试助手查看实时文字");
    } catch (_) {
      scheduleBridgeReconnect();
    }
  }, delay);
}

function connectBridge() {
  return new Promise((resolve, reject) => {
    if (!shouldReconnect || !stream) { reject(new Error("采集已停止")); return; }
    const candidate = new WebSocket(`ws://${location.host}/stream?token=${encodeURIComponent(token)}`);
    socket = candidate;
    let opened = false;
    candidate.addEventListener("open", () => {
      if (socket !== candidate || !shouldReconnect) { candidate.close(); return; }
      opened = true;
      reconnectAttempt = 0;
      resolve();
    }, { once: true });
    candidate.addEventListener("error", () => {
      if (!opened) reject(new Error("无法连接本机采集桥"));
    }, { once: true });
    candidate.addEventListener("close", event => {
      if (socket !== candidate) return;
      socket = null;
      if (!opened) reject(new Error("无法连接本机采集桥"));
      if ([1000, 1001, 1008, 4001].includes(event.code)) {
        const message = event.code === 4001
          ? "另一个采集页已接管系统音频，本页已停止共享"
          : "面试助手已停止，请从主控页重新开始监听";
        void stopCapture(message);
        return;
      }
      scheduleBridgeReconnect();
    });
  });
}

startButton.addEventListener("click", async () => {
  if (!token) { setStatus("采集令牌缺失，请从面试助手重新打开本页"); return; }
  startButton.disabled = true;
  setStatus("请选择整个屏幕并开启共享系统音频…");
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: { autoGainControl: false, echoCancellation: false, noiseSuppression: false }
    });
    const audioTrack = stream.getAudioTracks()[0];
    if (!audioTrack) throw new Error("没有共享到音频，请重新选择整个屏幕并开启共享系统音频");
    shouldReconnect = true;
    await connectBridge();

    context = new AudioContext({ sampleRate: 16000 });
    const workletCode = `class SystemAudioProcessor extends AudioWorkletProcessor {
      constructor() { super(); this.pending = new Float32Array(1024); this.offset = 0; }
      process(inputs) {
        const channels = inputs[0]; if (!channels || !channels.length) return true;
        for (let frame = 0; frame < channels[0].length; frame += 1) {
          let mixed = 0; for (const channel of channels) mixed += channel[frame] || 0;
          this.pending[this.offset++] = mixed / channels.length;
          if (this.offset === this.pending.length) {
            const done = this.pending; this.port.postMessage(done.buffer, [done.buffer]);
            this.pending = new Float32Array(1024); this.offset = 0;
          }
        }
        return true;
      }
    } registerProcessor("system-audio-processor", SystemAudioProcessor);`;
    const workletUrl = URL.createObjectURL(new Blob([workletCode], { type: "text/javascript" }));
    await context.audioWorklet.addModule(workletUrl);
    URL.revokeObjectURL(workletUrl);
    const source = context.createMediaStreamSource(new MediaStream([audioTrack]));
    processor = new AudioWorkletNode(context, "system-audio-processor");
    const silentGain = context.createGain(); silentGain.gain.value = 0;
    source.connect(processor).connect(silentGain).connect(context.destination);
    processor.port.onmessage = event => {
      const samples = new Float32Array(event.data);
      levelEl.style.width = `${Math.min(100, rms(samples) * 900)}%`;
      if (socket?.readyState !== WebSocket.OPEN) return;
      // If the local consumer stalls, reconnect to discard its old TCP backlog;
      // otherwise delayed interview speech would arrive seconds too late.
      if (socket.bufferedAmount > 64 * 1024) {
        socket.close(1011, "capture backlog exceeded");
        return;
      }
      const pcm = new Int16Array(samples.length);
      for (let i = 0; i < samples.length; i += 1) {
        const value = Math.max(-1, Math.min(1, samples[i]));
        pcm[i] = value < 0 ? value * 0x8000 : value * 0x7fff;
      }
      socket.send(pcm.buffer);
    };
    audioTrack.addEventListener("ended", () => void stopCapture());
    audioTrack.addEventListener("mute", () => setStatus("系统音频暂时静音，共享仍在保持"));
    audioTrack.addEventListener("unmute", () => setStatus("正在共享系统音频，可返回面试助手查看实时文字"));
    stopButton.disabled = false;
    setStatus("正在共享系统音频，可返回面试助手查看实时文字");
  } catch (error) {
    await stopCapture(error instanceof Error ? error.message : "无法开始系统音频采集");
  }
});
stopButton.addEventListener("click", () => void stopCapture());
window.addEventListener("beforeunload", () => stream?.getTracks().forEach(track => track.stop()));
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && context?.state === "suspended") void context.resume();
});
</script>
</body>
</html>"""


class BrowserAudioBridge:
    """Local top-level capture page and PCM WebSocket bridge."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self._callbacks: dict[str, _CaptureRegistration] = {}
        self._active_connections: dict[str, ServerConnection] = {}
        self._lock = threading.Lock()
        self._server = serve(
            self._handle_stream,
            host,
            port,
            compression=None,
            process_request=self._serve_capture_page,
            max_size=256 * 1024,
        )
        self.port = int(self._server.socket.getsockname()[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="browser-audio-bridge",
            daemon=True,
        )
        self._thread.start()

    def new_token(self) -> str:
        return secrets.token_urlsafe(24)

    def capture_url(self, token: str) -> str:
        return f"http://127.0.0.1:{self.port}/capture?token={html.escape(token, quote=True)}"

    def stream_url(self, token: str) -> str:
        """Return the local PCM/control WebSocket used by an embedded capture UI."""
        return f"ws://127.0.0.1:{self.port}/stream?token={token}"

    def register(
        self,
        token: str,
        callback: Callable[[bytes], None],
        *,
        on_control: Callable[[dict], None] | None = None,
        on_connect: Callable[[], None] | None = None,
        on_disconnect: Callable[[], None] | None = None,
    ) -> None:
        with self._lock:
            self._callbacks[token] = _CaptureRegistration(
                callback,
                receive_control=on_control,
                connected=on_connect,
                disconnected=on_disconnect,
            )

    def unregister(self, token: str) -> None:
        with self._lock:
            self._callbacks.pop(token, None)
            connection = self._active_connections.pop(token, None)
        if connection is not None:
            self._close_async(connection, 1000, "capture session ended")

    def close(self) -> None:
        with self._lock:
            active = list(self._active_connections.values())
            self._active_connections.clear()
            self._callbacks.clear()
        for connection in active:
            try:
                connection.close(1001, "capture bridge shutting down")
            except Exception as exc:
                logger.debug("Ignoring browser bridge shutdown close failure: %s", exc)
        self._server.shutdown()
        self._thread.join(timeout=2)

    def _callback(self, token: str) -> _CaptureRegistration | None:
        with self._lock:
            return self._callbacks.get(token)

    def _handle_stream(self, connection: ServerConnection) -> None:
        request_path = connection.request.path if connection.request else ""
        parsed = urlparse(request_path)
        token = parse_qs(parsed.query).get("token", [""])[0]
        registration = self._callback(token)
        if parsed.path != "/stream" or not token or registration is None:
            connection.close(1008, "invalid capture token")
            return
        with self._lock:
            # Re-check atomically: stop_listener may unregister the token after
            # the initial URL validation but before this handler takes ownership.
            if self._callbacks.get(token) is not registration:
                previous = None
                accepted = False
            else:
                # A duplicated capture tab would feed the same speech twice and
                # corrupt ASR. The newest explicit connection takes ownership.
                previous = self._active_connections.get(token)
                self._active_connections[token] = connection
                accepted = True
        if not accepted:
            connection.close(1008, "invalid capture token")
            return
        if previous is not None and previous is not connection:
            self._close_async(previous, 4001, "replaced by another capture page")
        try:
            if registration.connected:
                registration.connected()
            for message in connection:
                with self._lock:
                    current = self._callbacks.get(token)
                    is_active = self._active_connections.get(token) is connection
                    if current is not None and is_active and isinstance(message, bytes):
                        # Keep the active check and delivery atomic. Otherwise an
                        # old tab could leak one buffered frame after replacement.
                        current.receive_pcm(message)
                if current is None or not is_active:
                    connection.close(1000, "capture session ended")
                    return
                if isinstance(message, str) and current.receive_control:
                    try:
                        payload = json.loads(message)
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if isinstance(payload, dict):
                        current.receive_control(payload)
        except Exception as exc:
            logger.exception("Browser audio bridge stream handler failed: %s", exc)
            try:
                connection.close(1011, "local capture bridge error")
            except Exception as close_exc:
                logger.debug("Ignoring browser bridge close failure: %s", close_exc)
        finally:
            with self._lock:
                is_active = self._active_connections.get(token) is connection
                if is_active:
                    self._active_connections.pop(token, None)
                current = self._callbacks.get(token)
            if is_active and current is registration and registration.disconnected:
                try:
                    registration.disconnected()
                except Exception:
                    logger.exception("Browser audio disconnect callback failed")

    @staticmethod
    def _close_connection(connection: ServerConnection, code: int, reason: str) -> None:
        try:
            connection.close(code, reason)
        except Exception as exc:
            logger.debug("Ignoring browser capture close failure: %s", exc)

    def _close_async(self, connection: ServerConnection, code: int, reason: str) -> None:
        # A background/frozen browser tab can delay the close handshake. Never
        # let that block listener stop or activation of a replacement tab.
        threading.Thread(
            target=self._close_connection,
            args=(connection, code, reason),
            name="browser-audio-close",
            daemon=True,
        ).start()

    @staticmethod
    def _serve_capture_page(connection: ServerConnection, request: Request) -> Response | None:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        parsed = urlparse(request.path)
        if parsed.path != "/capture":
            body = b"Not found"
            return Response(
                404,
                "Not Found",
                Headers({"Content-Type": "text/plain", "Content-Length": str(len(body))}),
                body,
            )
        body = CAPTURE_PAGE.encode("utf-8")
        return Response(
            200,
            "OK",
            Headers(
                {
                    "Content-Type": "text/html; charset=utf-8",
                    "Content-Length": str(len(body)),
                    "Cache-Control": "no-store",
                    "Permissions-Policy": "display-capture=(self)",
                }
            ),
            body,
        )
