"""Monitor metrics and logical sizing for the mixed Tk and CustomTkinter UI."""
from dataclasses import dataclass
import sys

MIN_VIEWPORT = (800, 520)
WINDOW_MARGINS = (40, 70)


@dataclass(frozen=True)
class Display:
    work: tuple[int, int, int, int]
    resolution: tuple[int, int]
    dpi: float

    @property
    def scale(self) -> float:
        # Some high-resolution displays keep Windows text scaling at 100%.
        # Increase the UI modestly with resolution in that case.
        width, height = sorted(self.resolution, reverse=True)
        resolution_scale = min(width / 1920, height / 1080)
        preferred = max(1, self.dpi / 96, resolution_scale)
        left, top, right, bottom = self.work
        min_width = MIN_VIEWPORT[0] + WINDOW_MARGINS[0]
        min_height = MIN_VIEWPORT[1] + WINDOW_MARGINS[1]
        return min(preferred, (right - left) / min_width, (bottom - top) / min_height)


def enable_monitor_dpi():
    if sys.platform == "win32":
        from ctypes import windll

        # Windows 8.1+ per-monitor DPI awareness. Windows may already have set it.
        windll.shcore.SetProcessDpiAwareness(2)


def current_display(window) -> Display:
    if sys.platform == "win32":
        from ctypes import Structure, byref, sizeof, windll, wintypes

        class MonitorInfo(Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        monitor_from_window = windll.user32.MonitorFromWindow
        monitor_from_window.argtypes = [wintypes.HWND, wintypes.DWORD]
        monitor_from_window.restype = wintypes.HANDLE
        monitor = monitor_from_window(window.winfo_id(), 2)
        info = MonitorInfo(cbSize=sizeof(MonitorInfo))
        get_info = windll.user32.GetMonitorInfoW
        get_info.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
        if get_info(monitor, byref(info)):
            get_dpi = windll.shcore.GetDpiForMonitor
            get_dpi.argtypes = [wintypes.HANDLE, wintypes.INT, wintypes.LPUINT, wintypes.LPUINT]
            dpi_x, dpi_y = wintypes.UINT(96), wintypes.UINT(96)
            get_dpi(monitor, 0, byref(dpi_x), byref(dpi_y))
            bounds, work = info.rcMonitor, info.rcWork
            return Display(
                (work.left, work.top, work.right, work.bottom),
                (bounds.right - bounds.left, bounds.bottom - bounds.top),
                dpi_x.value,
            )

    width, height = window.winfo_screenwidth(), window.winfo_screenheight()
    return Display((0, 0, width, height), (width, height), window.winfo_fpixels("1i"))


def pixels(widget, value: float) -> int:
    return round(value * getattr(widget.winfo_toplevel(), "ui_scale", 1))

