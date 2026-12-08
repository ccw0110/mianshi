from __future__ import annotations

import ctypes
import logging
import sys
import time
import tkinter as tk
import tkinter.font as tkfont
from typing import Any

from interview_assistant.capture_protection import (
    CaptureProtectionResult,
    protect_tk_window_from_capture,
)
from interview_assistant.overlay_channel import OVERLAY_MUTEX_NAME, OverlayStateChannel
from interview_assistant.overlay_model import (
    answer_text_for_display,
    choose_answer_font_size,
    cue_answer_text,
    move_overlay_selection,
    navigable_snapshot_ids,
    resolve_overlay_selection,
    selected_snapshot_item,
    snapshot_navigation_items,
)
from interview_assistant.runtime_logging import configure_runtime_logging


BACKGROUND = "#0e1117"
PANEL = "#151a23"
BORDER = "#343b4a"
TEXT = "#f5f7fb"
MUTED = "#99a2b3"
ACCENT = "#ff5b61"
ACTIVE = "#49a5ff"
FONT = "Microsoft YaHei UI"
POLL_INTERVAL_MS = 200
STALE_AFTER_SECONDS = 5.0
HISTORY_WIDTH = 196
logger = logging.getLogger(__name__)


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def _acquire_single_instance() -> tuple[Any, Any] | tuple[None, None]:
    if sys.platform != "win32":
        return object(), None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel32.CloseHandle.restype = ctypes.c_bool
    handle = kernel32.CreateMutexW(None, False, OVERLAY_MUTEX_NAME)
    if not handle:
        return None, kernel32
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return None, kernel32
    return handle, kernel32


class AnswerOverlay:
    def __init__(self, channel: OverlayStateChannel) -> None:
        self.channel = channel
        self.snapshot: dict[str, Any] = {}
        self.selected_id: Any = None
        self.follow_latest = True
        self.last_snapshot_at = 0.0
        self.last_render_signature: tuple[Any, ...] | None = None
        self.collapsed = False
        self.expanded_geometry = ""
        self.drag_origin: tuple[int, int, int, int] | None = None
        self.resize_origin: tuple[int, int, int, int] | None = None
        self.history_ids: list[Any] = []
        self.last_history_signature: tuple[Any, ...] | None = None
        self.fit_after_id: str | None = None
        self.updating_history = False
        self.cue_mode = True
        self.rendered_item_id: Any = None

        self.root = tk.Tk()
        self.root.title("Workspace Panel")
        self.root.configure(bg=BORDER)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.minsize(680, 300)
        width, height = 900, 520
        x = max(24, self.root.winfo_screenwidth() - width - 40)
        self.root.geometry(f"{width}x{height}+{x}+70")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.shell = tk.Frame(self.root, bg=BACKGROUND, highlightthickness=1, highlightbackground=BORDER)
        self.shell.pack(fill="both", expand=True)

        self.title_bar = tk.Frame(self.shell, bg=PANEL, height=38, cursor="fleur")
        self.title_bar.pack(fill="x")
        self.title_bar.pack_propagate(False)

        self.status_dot = tk.Label(
            self.title_bar, text="●", fg=MUTED, bg=PANEL, font=(FONT, 10, "bold")
        )
        self.status_dot.pack(side="left", padx=(12, 5))
        self.status_label = tk.Label(
            self.title_bar,
            text="等待主控连接…",
            fg=MUTED,
            bg=PANEL,
            font=(FONT, 10),
            anchor="w",
        )
        self.status_label.pack(side="left", fill="x", expand=True)
        self.counter_label = tk.Label(
            self.title_bar, text="0 / 0", fg=MUTED, bg=PANEL, font=(FONT, 9)
        )
        self.counter_label.pack(side="left", padx=8)
        self.collapse_button = self._title_button("—", self.toggle_collapse)
        self.close_button = self._title_button("×", self.close)

        self.body = tk.Frame(self.shell, bg=BACKGROUND)
        self.body.pack(fill="both", expand=True, padx=12, pady=(10, 7))

        self.history_panel = tk.Frame(
            self.body,
            bg=PANEL,
            width=HISTORY_WIDTH,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.history_panel.pack(side="left", fill="y", padx=(0, 12))
        self.history_panel.pack_propagate(False)
        self.history_title = tk.Label(
            self.history_panel,
            text="历史问题 · 最新在上",
            fg=MUTED,
            bg=PANEL,
            font=(FONT, 9),
            anchor="w",
        )
        self.history_title.pack(fill="x", padx=10, pady=(9, 5))
        self.history_list = tk.Listbox(
            self.history_panel,
            bg=PANEL,
            fg=TEXT,
            selectbackground=ACCENT,
            selectforeground="#ffffff",
            activestyle="none",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            font=(FONT, 10),
            cursor="hand2",
            exportselection=False,
            selectmode="browse",
            takefocus=False,
        )
        self.history_list.pack(fill="both", expand=True, padx=6, pady=(0, 7))
        self.history_list.bind("<<ListboxSelect>>", self._select_history_item)
        self.history_list.bind("<ButtonRelease-1>", self._finish_history_click, add="+")
        self.history_list.bind("<MouseWheel>", self._scroll_history)

        self.content = tk.Frame(self.body, bg=BACKGROUND)
        self.content.pack(side="left", fill="both", expand=True)

        self.question_label = tk.Label(
            self.content,
            text="等待生成问题",
            fg=TEXT,
            bg=BACKGROUND,
            font=(FONT, 13, "bold"),
            anchor="w",
            justify="left",
            wraplength=700,
        )
        self.question_label.pack(fill="x", pady=(0, 7))

        self.answer = tk.Text(
            self.content,
            bg=BACKGROUND,
            fg=TEXT,
            insertbackground=TEXT,
            selectbackground="#275a89",
            selectforeground=TEXT,
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            wrap="word",
            font=(FONT, 12),
            spacing1=1,
            spacing3=3,
            padx=0,
            pady=0,
            cursor="arrow",
        )
        self.answer.pack(fill="both", expand=True)
        self.answer.insert("1.0", "主控页开始监听后，答案会显示在这里。")
        self.answer.configure(state="disabled")

        self.footer = tk.Frame(self.shell, bg=PANEL, height=30)
        self.footer.pack(side="bottom", fill="x", before=self.body)
        self.footer.pack_propagate(False)
        tk.Label(
            self.footer,
            text="↑ 较新    ↓ 更早    → 回到最新",
            fg=MUTED,
            bg=PANEL,
            font=(FONT, 9),
        ).pack(side="left", padx=12)
        self.follow_label = tk.Label(
            self.footer, text="跟随最新", fg=ACTIVE, bg=PANEL, font=(FONT, 9, "bold")
        )
        self.follow_label.pack(side="right", padx=(8, 16))
        self.view_label = tk.Label(
            self.footer,
            text="提词卡 · Tab 看全文",
            fg=ACTIVE,
            bg=PANEL,
            font=(FONT, 9, "bold"),
            cursor="hand2",
        )
        self.view_label.pack(side="right", padx=8)
        self.view_label.bind("<Button-1>", self.toggle_cue_mode)
        self.resize_grip = tk.Label(
            self.footer, text="◢", fg=MUTED, bg=PANEL, font=("Segoe UI Symbol", 10), cursor="size_nw_se"
        )
        self.resize_grip.place(relx=1.0, rely=1.0, anchor="se")

        for widget in (self.title_bar, self.status_dot, self.status_label, self.counter_label):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._drag)
        self.resize_grip.bind("<ButtonPress-1>", self._start_resize)
        self.resize_grip.bind("<B1-Motion>", self._resize)
        for widget in (
            self.shell,
            self.body,
            self.content,
            self.question_label,
            self.footer,
            self.follow_label,
            self.history_panel,
            self.history_title,
        ):
            widget.bind("<ButtonPress-1>", lambda _event: self.root.focus_set(), add="+")
        self.answer.bind("<ButtonPress-1>", lambda _event: self.answer.focus_set(), add="+")
        self.root.bind_all("<Up>", lambda _event: self.navigate(-1))
        self.root.bind_all("<Down>", lambda _event: self.navigate(1))
        self.root.bind_all("<Right>", lambda _event: self.follow_newest())
        self.root.bind_all("<Tab>", self.toggle_cue_mode)
        self.root.bind("<Configure>", self._on_configure)
        self.capture_protection = self._enable_capture_protection()
        if self.capture_protection.supported and not self.capture_protection.fully_excluded:
            # A Tk wrapper can finish mapping just after winfo_id() first
            # becomes available. Retry once after the native window has settled
            # before treating a fallback/failure as final.
            self.root.after(250, self._retry_capture_protection)
        self.root.after(POLL_INTERVAL_MS, self.poll)

    def _enable_capture_protection(self) -> CaptureProtectionResult:
        result = protect_tk_window_from_capture(self.root)
        if result.fully_excluded:
            logger.info(
                "Desktop overlay excluded from supported screen capture APIs (HWND=%s)",
                result.hwnd,
            )
        elif result.applied:
            logger.warning(
                "Desktop overlay capture exclusion fell back to WDA_MONITOR "
                "(HWND=%s, primary_error=%s)",
                result.hwnd,
                result.primary_error_code,
            )
        elif result.supported:
            logger.warning(
                "Desktop overlay capture exclusion could not be enabled "
                "(HWND=%s, error=%s): %s",
                result.hwnd,
                result.error_code,
                result.detail,
            )
        return result

    def _retry_capture_protection(self) -> None:
        if self.capture_protection.fully_excluded:
            return
        self.capture_protection = self._enable_capture_protection()
        self.render(force=True)

    def _title_button(self, text: str, command) -> tk.Button:
        button = tk.Button(
            self.title_bar,
            text=text,
            command=command,
            fg=TEXT,
            bg=PANEL,
            activeforeground=TEXT,
            activebackground=BORDER,
            relief="flat",
            borderwidth=0,
            width=4,
            font=(FONT, 11),
            cursor="hand2",
        )
        button.pack(side="left", fill="y")
        return button

    def _start_drag(self, event) -> None:
        self.root.focus_set()
        self.drag_origin = (event.x_root, event.y_root, self.root.winfo_x(), self.root.winfo_y())

    def _drag(self, event) -> None:
        if self.drag_origin is None:
            return
        start_x, start_y, window_x, window_y = self.drag_origin
        self.root.geometry(f"+{window_x + event.x_root - start_x}+{window_y + event.y_root - start_y}")

    def _start_resize(self, event) -> None:
        self.root.focus_set()
        self.resize_origin = (
            event.x_root,
            event.y_root,
            self.root.winfo_width(),
            self.root.winfo_height(),
        )

    def _resize(self, event) -> None:
        if self.resize_origin is None or self.collapsed:
            return
        start_x, start_y, width, height = self.resize_origin
        new_width = max(680, width + event.x_root - start_x)
        new_height = max(300, height + event.y_root - start_y)
        self.root.geometry(f"{new_width}x{new_height}")

    def _on_configure(self, event) -> None:
        if event.widget is not self.root:
            return
        self.question_label.configure(
            wraplength=max(370, self.root.winfo_width() - HISTORY_WIDTH - 62)
        )
        if self.fit_after_id is not None:
            try:
                self.root.after_cancel(self.fit_after_id)
            except tk.TclError:
                pass
        self.fit_after_id = self.root.after(80, self._fit_answer_font)

    def toggle_collapse(self) -> None:
        if not self.collapsed:
            self.expanded_geometry = self.root.geometry()
            self.body.pack_forget()
            self.footer.pack_forget()
            self.root.minsize(360, 38)
            self.root.geometry(f"{max(460, self.root.winfo_width())}x38")
            self.collapse_button.configure(text="□")
            self.collapsed = True
        else:
            self.root.minsize(680, 300)
            self.footer.pack(side="bottom", fill="x")
            self.body.pack(fill="both", expand=True, padx=12, pady=(10, 7))
            if self.expanded_geometry:
                self.root.geometry(self.expanded_geometry)
            self.collapse_button.configure(text="—")
            self.collapsed = False

    def navigate(self, offset: int) -> str:
        if not navigable_snapshot_ids(self.snapshot):
            return "break"
        self.selected_id = move_overlay_selection(self.snapshot, self.selected_id, offset)
        self.follow_latest = False
        self.render(force=True)
        return "break"

    def _select_history_item(self, _event=None) -> None:
        if self.updating_history:
            return
        selected = self.history_list.curselection()
        if not selected:
            return
        index = int(selected[0])
        if index >= len(self.history_ids):
            return
        next_id = self.history_ids[index]
        if next_id == self.selected_id and not self.follow_latest:
            return
        self.selected_id = next_id
        self.follow_latest = False
        self.render(force=True)

    def _finish_history_click(self, _event=None) -> str:
        self._select_history_item()
        self.root.focus_set()
        return "break"

    def _scroll_history(self, event) -> str:
        step = -1 if event.delta > 0 else 1
        self.history_list.yview_scroll(step, "units")
        return "break"

    def follow_newest(self) -> str:
        self.follow_latest = True
        self.selected_id = resolve_overlay_selection(self.snapshot, self.selected_id, True)
        self.render(force=True)
        return "break"

    def toggle_cue_mode(self, _event=None) -> str:
        self.cue_mode = not self.cue_mode
        self.view_label.configure(
            text="提词卡 · Tab 看全文" if self.cue_mode else "完整答案 · Tab 看提词卡",
            fg=ACTIVE if self.cue_mode else MUTED,
        )
        self.render(force=True)
        return "break"

    def poll(self) -> None:
        try:
            snapshot = self.channel.read()
            if snapshot:
                self.snapshot = snapshot
                self.last_snapshot_at = float(snapshot.get("updated_at", 0.0) or 0.0)
                self.selected_id = resolve_overlay_selection(
                    self.snapshot, self.selected_id, self.follow_latest
                )
            self.render()
        except (OSError, ValueError, tk.TclError):
            pass
        finally:
            try:
                self.root.after(POLL_INTERVAL_MS, self.poll)
            except tk.TclError:
                pass

    def render(self, force: bool = False) -> None:
        ids = navigable_snapshot_ids(self.snapshot)
        item = selected_snapshot_item(self.snapshot, self.selected_id)
        status = str(self.snapshot.get("listener_status", "") or "等待主控连接…")
        stale = not self.last_snapshot_at or time.time() - self.last_snapshot_at > STALE_AFTER_SECONDS
        if stale:
            status_text = "等待主控连接…" if not self.last_snapshot_at else "主控连接中断，等待恢复…"
            status_color = MUTED
        elif any(word in status for word in ("错误", "失败")):
            status_text = status
            status_color = ACCENT
        elif any(word in status for word in ("识别", "生成", "收集", "捕获", "启动")):
            status_text = status
            status_color = "#ffbd4a"
        else:
            status_text = status
            status_color = "#55d187"

        if self.capture_protection.supported and not self.capture_protection.fully_excluded:
            if self.capture_protection.applied:
                status_text = f"捕获保护仅隐藏内容 · {status_text}"
                status_color = "#ffbd4a"
            else:
                status_text = f"屏幕捕获保护未生效 · {status_text}"
                status_color = ACCENT

        try:
            position = ids.index(self.selected_id) + 1 if self.selected_id in ids else 0
        except ValueError:
            position = 0
        question = str(item.get("question", "")) if item else "等待生成问题"
        answer = answer_text_for_display(item) if item else "主控页开始监听后，答案会显示在这里。"
        if item and item.get("generating") and not answer.strip():
            answer = "正在生成答案…"
        if item and self.cue_mode and answer.strip() and not item.get("failed"):
            answer = cue_answer_text(answer)
        signature = (
            status_text,
            status_color,
            position,
            len(ids),
            question,
            answer,
            self.follow_latest,
            self.cue_mode,
        )
        if not force and signature == self.last_render_signature:
            return
        self.last_render_signature = signature

        self.status_dot.configure(fg=status_color)
        self.status_label.configure(text=status_text, fg=status_color)
        self.counter_label.configure(text=f"{position} / {len(ids)}")
        question_size = 11 if len(question) > 70 else 12 if len(question) > 38 else 13
        self.question_label.configure(text=question, font=(FONT, question_size, "bold"))
        self.follow_label.configure(
            text="跟随最新" if self.follow_latest else "已选历史题",
            fg=ACTIVE if self.follow_latest else MUTED,
        )

        self._render_history()

        old_view = self.answer.yview()
        item_id = item.get("id") if item else None
        same_item = item_id == self.rendered_item_id
        self.answer.configure(state="normal")
        previous_text = self.answer.get("1.0", "end-1c")
        if same_item and answer.startswith(previous_text):
            self.answer.insert("end", answer[len(previous_text):])
        else:
            self.answer.delete("1.0", "end")
            self.answer.insert("1.0", answer)
        self.answer.configure(state="disabled")
        if not same_item:
            self.answer.yview_moveto(0.0)
        elif old_view:
            self.answer.yview_moveto(old_view[0])
        self.rendered_item_id = item_id
        self._fit_answer_font()

    def _render_history(self) -> None:
        rows = snapshot_navigation_items(self.snapshot)
        signature = tuple(
            (row["id"], row["question"], bool(row["generating"]), bool(row["failed"]))
            for row in rows
        )
        self.updating_history = True
        try:
            if signature != self.last_history_signature:
                self.history_list.delete(0, "end")
                self.history_ids = []
                for index, row in enumerate(rows, start=1):
                    question = " ".join(str(row["question"]).split())
                    marker = "…" if row["generating"] else f"⚠{index}" if row["failed"] else str(index)
                    self.history_list.insert("end", f" {marker}  {question}")
                    self.history_ids.append(row["id"])
                self.last_history_signature = signature
            self.history_list.selection_clear(0, "end")
            if self.selected_id in self.history_ids:
                selected_index = self.history_ids.index(self.selected_id)
                self.history_list.selection_set(selected_index)
                self.history_list.activate(selected_index)
                self.history_list.see(selected_index)
        finally:
            self.updating_history = False

    def _fit_answer_font(self) -> None:
        self.fit_after_id = None
        if self.collapsed:
            return
        try:
            text = self.answer.get("1.0", "end-1c")
            estimated_size = choose_answer_font_size(
                text,
                max(320, self.answer.winfo_width() - 8),
                max(120, self.answer.winfo_height() - 6),
            )
            available_height = max(120, self.answer.winfo_height() - 6)
            start_size = min(14, estimated_size + 1)
            chosen_size = 12
            for size in range(start_size, 11, -1):
                current_font = tkfont.Font(font=self.answer.cget("font"))
                if int(current_font.cget("size")) != size:
                    self.answer.configure(font=(FONT, size))
                self.root.update_idletasks()
                counted = self.answer.count("1.0", "end-1c", "displaylines")
                display_lines = int(counted[0]) if counted else 1
                line_height = tkfont.Font(font=self.answer.cget("font")).metrics("linespace")
                needed_height = display_lines * (line_height + 2)
                if needed_height <= available_height:
                    chosen_size = size
                    break
            current_font = tkfont.Font(font=self.answer.cget("font"))
            if int(current_font.cget("size")) != chosen_size:
                self.answer.configure(font=(FONT, chosen_size))
        except tk.TclError:
            pass

    def close(self) -> None:
        try:
            self.channel.close()
        finally:
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    configure_runtime_logging(filename="overlay.log")
    _enable_windows_dpi_awareness()
    mutex_handle, kernel32 = _acquire_single_instance()
    if mutex_handle is None:
        return 0
    try:
        with OverlayStateChannel() as channel:
            AnswerOverlay(channel).run()
    finally:
        if kernel32 is not None and mutex_handle is not None:
            kernel32.CloseHandle(mutex_handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
