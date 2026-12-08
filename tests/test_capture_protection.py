from __future__ import annotations

from interview_assistant.capture_protection import (
    ERROR_INVALID_WINDOW_HANDLE,
    WDA_EXCLUDEFROMCAPTURE,
    WDA_MONITOR,
    protect_hwnd_from_capture,
    protect_tk_window_from_capture,
)


class FakeCaptureApi:
    def __init__(self) -> None:
        self.valid_windows = {101, 202}
        self.root = 202
        self.owner_process_id = 700
        self.affinity_results = {
            WDA_EXCLUDEFROMCAPTURE: True,
            WDA_MONITOR: True,
        }
        self.affinity_errors = {
            WDA_EXCLUDEFROMCAPTURE: 0,
            WDA_MONITOR: 0,
        }
        self.error = 0
        self.calls: list[tuple[int, int]] = []

    def is_window(self, hwnd: int) -> bool:
        return hwnd in self.valid_windows

    def root_ancestor(self, hwnd: int) -> int:
        assert hwnd == 101
        return self.root

    def window_process_id(self, hwnd: int) -> int:
        assert hwnd == self.root
        return self.owner_process_id

    def set_affinity(self, hwnd: int, affinity: int) -> bool:
        self.calls.append((hwnd, affinity))
        self.error = self.affinity_errors[affinity]
        return self.affinity_results[affinity]

    def last_error(self) -> int:
        return self.error


class FakeTkWindow:
    def __init__(self, hwnd: int = 101) -> None:
        self.hwnd = hwnd
        self.updated = False

    def update_idletasks(self) -> None:
        self.updated = True

    def winfo_id(self) -> int:
        assert self.updated
        return self.hwnd


def test_non_windows_platform_is_a_safe_noop() -> None:
    result = protect_hwnd_from_capture(123, platform_name="linux")

    assert result.supported is False
    assert result.applied is False
    assert result.fully_excluded is False
    assert result.error_code == 0


def test_resolves_tk_client_to_owned_top_level_before_excluding() -> None:
    api = FakeCaptureApi()
    window = FakeTkWindow()

    result = protect_tk_window_from_capture(
        window,
        platform_name="win32",
        process_id=700,
        api=api,
    )

    assert window.updated is True
    assert result.applied is True
    assert result.fully_excluded is True
    assert result.hwnd == 202
    assert result.affinity == WDA_EXCLUDEFROMCAPTURE
    assert api.calls == [(202, WDA_EXCLUDEFROMCAPTURE)]


def test_falls_back_to_monitor_affinity_and_preserves_primary_error() -> None:
    api = FakeCaptureApi()
    api.affinity_results[WDA_EXCLUDEFROMCAPTURE] = False
    api.affinity_errors[WDA_EXCLUDEFROMCAPTURE] = 87

    result = protect_hwnd_from_capture(
        101,
        platform_name="win32",
        process_id=700,
        api=api,
    )

    assert result.applied is True
    assert result.fully_excluded is False
    assert result.affinity == WDA_MONITOR
    assert result.primary_error_code == 87
    assert api.calls == [
        (202, WDA_EXCLUDEFROMCAPTURE),
        (202, WDA_MONITOR),
    ]


def test_reports_get_last_error_when_both_affinity_modes_fail() -> None:
    api = FakeCaptureApi()
    api.affinity_results = {
        WDA_EXCLUDEFROMCAPTURE: False,
        WDA_MONITOR: False,
    }
    api.affinity_errors = {
        WDA_EXCLUDEFROMCAPTURE: 87,
        WDA_MONITOR: 5,
    }

    result = protect_hwnd_from_capture(
        101,
        platform_name="win32",
        process_id=700,
        api=api,
    )

    assert result.applied is False
    assert result.fully_excluded is False
    assert result.error_code == 5
    assert result.primary_error_code == 87


def test_rejects_top_level_window_owned_by_another_process() -> None:
    api = FakeCaptureApi()
    api.owner_process_id = 701

    result = protect_hwnd_from_capture(
        101,
        platform_name="win32",
        process_id=700,
        api=api,
    )

    assert result.applied is False
    assert result.error_code == ERROR_INVALID_WINDOW_HANDLE
    assert api.calls == []


def test_invalid_native_window_is_reported_without_setting_affinity() -> None:
    api = FakeCaptureApi()
    api.valid_windows.remove(101)

    result = protect_hwnd_from_capture(
        101,
        platform_name="win32",
        process_id=700,
        api=api,
    )

    assert result.applied is False
    assert result.error_code == ERROR_INVALID_WINDOW_HANDLE
    assert api.calls == []
