from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from typing import Any, Protocol


WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GA_ROOT = 2
ERROR_INVALID_WINDOW_HANDLE = 1400


class _CaptureApi(Protocol):
    def is_window(self, hwnd: int) -> bool: ...

    def root_ancestor(self, hwnd: int) -> int: ...

    def window_process_id(self, hwnd: int) -> int: ...

    def set_affinity(self, hwnd: int, affinity: int) -> bool: ...

    def last_error(self) -> int: ...


@dataclass(frozen=True)
class CaptureProtectionResult:
    """Outcome of applying Win32 display affinity to one top-level window."""

    supported: bool
    applied: bool
    fully_excluded: bool
    hwnd: int | None = None
    affinity: int | None = None
    error_code: int = 0
    primary_error_code: int = 0
    detail: str = ""


class _Win32CaptureApi:
    def __init__(self) -> None:
        from ctypes import wintypes

        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.IsWindow.argtypes = (wintypes.HWND,)
        self._user32.IsWindow.restype = wintypes.BOOL
        self._user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self._user32.GetAncestor.restype = wintypes.HWND
        self._user32.GetWindowThreadProcessId.argtypes = (
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        )
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
        self._user32.SetWindowDisplayAffinity.restype = wintypes.BOOL

    def is_window(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindow(hwnd))

    def root_ancestor(self, hwnd: int) -> int:
        return int(self._user32.GetAncestor(hwnd, GA_ROOT) or 0)

    def window_process_id(self, hwnd: int) -> int:
        from ctypes import wintypes

        process_id = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        return int(process_id.value)

    def set_affinity(self, hwnd: int, affinity: int) -> bool:
        ctypes.set_last_error(0)
        return bool(self._user32.SetWindowDisplayAffinity(hwnd, affinity))

    def last_error(self) -> int:
        return int(ctypes.get_last_error())


def protect_hwnd_from_capture(
    hwnd: int,
    *,
    platform_name: str | None = None,
    process_id: int | None = None,
    api: _CaptureApi | None = None,
) -> CaptureProtectionResult:
    """Exclude an owned top-level HWND from common Windows capture APIs.

    ``WDA_EXCLUDEFROMCAPTURE`` is preferred. ``WDA_MONITOR`` is retained as a
    best-effort fallback for older Windows builds: it normally blanks the
    protected content instead of removing the window from a capture entirely.
    """

    current_platform = sys.platform if platform_name is None else platform_name
    if current_platform != "win32":
        return CaptureProtectionResult(
            supported=False,
            applied=False,
            fully_excluded=False,
            detail="Display-affinity capture protection is only available on Windows.",
        )

    if not hwnd:
        return CaptureProtectionResult(
            supported=True,
            applied=False,
            fully_excluded=False,
            error_code=ERROR_INVALID_WINDOW_HANDLE,
            detail="The window handle is empty.",
        )

    try:
        capture_api = api or _Win32CaptureApi()
        raw_hwnd = int(hwnd)
        if not capture_api.is_window(raw_hwnd):
            return CaptureProtectionResult(
                supported=True,
                applied=False,
                fully_excluded=False,
                hwnd=raw_hwnd,
                error_code=ERROR_INVALID_WINDOW_HANDLE,
                detail="The Tk window handle is not a valid Windows window.",
            )

        # Tk's winfo_id() may identify its client child. SetWindowDisplayAffinity
        # accepts only a top-level window, so always resolve GA_ROOT first.
        top_level_hwnd = capture_api.root_ancestor(raw_hwnd)
        if not top_level_hwnd or not capture_api.is_window(top_level_hwnd):
            return CaptureProtectionResult(
                supported=True,
                applied=False,
                fully_excluded=False,
                hwnd=raw_hwnd,
                error_code=capture_api.last_error() or ERROR_INVALID_WINDOW_HANDLE,
                detail="Could not resolve a valid top-level Windows window.",
            )

        expected_process_id = os.getpid() if process_id is None else process_id
        owner_process_id = capture_api.window_process_id(top_level_hwnd)
        if owner_process_id != expected_process_id:
            return CaptureProtectionResult(
                supported=True,
                applied=False,
                fully_excluded=False,
                hwnd=top_level_hwnd,
                error_code=ERROR_INVALID_WINDOW_HANDLE,
                detail="The top-level window is not owned by this process.",
            )

        if capture_api.set_affinity(top_level_hwnd, WDA_EXCLUDEFROMCAPTURE):
            return CaptureProtectionResult(
                supported=True,
                applied=True,
                fully_excluded=True,
                hwnd=top_level_hwnd,
                affinity=WDA_EXCLUDEFROMCAPTURE,
                detail="The overlay is excluded from supported capture APIs.",
            )

        primary_error = capture_api.last_error()
        if capture_api.set_affinity(top_level_hwnd, WDA_MONITOR):
            return CaptureProtectionResult(
                supported=True,
                applied=True,
                fully_excluded=False,
                hwnd=top_level_hwnd,
                affinity=WDA_MONITOR,
                primary_error_code=primary_error,
                detail="Full exclusion is unavailable; protected content uses monitor-only fallback.",
            )

        fallback_error = capture_api.last_error()
        return CaptureProtectionResult(
            supported=True,
            applied=False,
            fully_excluded=False,
            hwnd=top_level_hwnd,
            error_code=fallback_error or primary_error,
            primary_error_code=primary_error,
            detail="Windows rejected both display-affinity modes.",
        )
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        return CaptureProtectionResult(
            supported=True,
            applied=False,
            fully_excluded=False,
            hwnd=int(hwnd) if hwnd else None,
            error_code=int(ctypes.get_last_error()) if current_platform == "win32" else 0,
            detail=f"Display-affinity setup failed: {exc}",
        )


def protect_tk_window_from_capture(
    window: Any,
    *,
    platform_name: str | None = None,
    process_id: int | None = None,
    api: _CaptureApi | None = None,
) -> CaptureProtectionResult:
    """Resolve a mapped Tk window and apply capture protection to its HWND."""

    current_platform = sys.platform if platform_name is None else platform_name
    if current_platform != "win32":
        return protect_hwnd_from_capture(
            0,
            platform_name=current_platform,
            process_id=process_id,
            api=api,
        )

    try:
        # Ensure Tk has created the native client and wrapper windows.
        window.update_idletasks()
        hwnd = int(window.winfo_id())
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        return CaptureProtectionResult(
            supported=True,
            applied=False,
            fully_excluded=False,
            error_code=ERROR_INVALID_WINDOW_HANDLE,
            detail=f"Could not obtain the Tk window handle: {exc}",
        )

    return protect_hwnd_from_capture(
        hwnd,
        platform_name=current_platform,
        process_id=process_id,
        api=api,
    )
