from __future__ import annotations

import json
import mmap
import struct
import sys
import threading
import time
from typing import Any


OVERLAY_CHANNEL_NAME = "Local\\WorkspaceRuntimeStateV1"
OVERLAY_CHANNEL_SIZE = 4 * 1024 * 1024
OVERLAY_MUTEX_NAME = "Local\\WorkspacePanelSingletonV1"
_HEADER = struct.Struct("<QI")


def is_overlay_running(mutex_name: str = OVERLAY_MUTEX_NAME) -> bool:
    """Return whether the desktop overlay currently owns its named mutex."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenMutexW.argtypes = (ctypes.c_uint32, ctypes.c_bool, ctypes.c_wchar_p)
        kernel32.OpenMutexW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_bool
        synchronize = 0x00100000
        handle = kernel32.OpenMutexW(synchronize, False, mutex_name)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    except (AttributeError, OSError):
        return False


class OverlayStateChannel:
    """Lock-free cross-process snapshots backed by Windows named shared memory."""

    def __init__(
        self,
        name: str = OVERLAY_CHANNEL_NAME,
        size: int = OVERLAY_CHANNEL_SIZE,
    ) -> None:
        self.name = name
        self.size = size
        self._lock = threading.RLock()
        self._map = mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_WRITE)
        self._version = self._read_header()[0]
        if self._version % 2:
            self._version += 1

    def close(self) -> None:
        with self._lock:
            if self._map is not None:
                self._map.close()
                self._map = None

    def write(self, snapshot: dict[str, Any]) -> None:
        payload = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(payload) > self.size - _HEADER.size:
            raise ValueError("悬浮窗状态超过共享内存容量")
        with self._lock:
            if self._map is None:
                return
            current_version = self._read_header()[0]
            base_version = max(self._version, current_version)
            if base_version % 2:
                base_version += 1
            writing_version = base_version + 1
            complete_version = writing_version + 1

            self._map.seek(0)
            self._map.write(_HEADER.pack(writing_version, 0))
            self._map.seek(_HEADER.size)
            self._map.write(payload)
            self._map.seek(0)
            self._map.write(_HEADER.pack(complete_version, len(payload)))
            self._map.flush()
            self._version = complete_version

    def read(self) -> dict[str, Any] | None:
        for _ in range(3):
            with self._lock:
                if self._map is None:
                    return None
                first_version, length = self._read_header()
                if first_version % 2 or length <= 0 or length > self.size - _HEADER.size:
                    payload = b""
                    second_version = first_version
                else:
                    self._map.seek(_HEADER.size)
                    payload = self._map.read(length)
                    second_version, second_length = self._read_header()
                    if second_length != length:
                        second_version = -1
            if first_version == second_version and first_version % 2 == 0 and payload:
                try:
                    value = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    value = None
                return value if isinstance(value, dict) else None
            time.sleep(0.001)
        return None

    def _read_header(self) -> tuple[int, int]:
        if self._map is None:
            return 0, 0
        self._map.seek(0)
        raw = self._map.read(_HEADER.size)
        if len(raw) != _HEADER.size:
            return 0, 0
        return _HEADER.unpack(raw)

    def __enter__(self) -> "OverlayStateChannel":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
