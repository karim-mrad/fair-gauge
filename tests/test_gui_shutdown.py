from threading import Event
import tkinter as tk

import pytest

from fair_gauge.gui.app import AuditApp
from fair_gauge.gui.widgets import ProgressBar


def test_window_close_cleans_up_progress_and_pending_callbacks():
    try:
        app = AuditApp()
    except tk.TclError as error:
        if "init.tcl" in str(error) or "display" in str(error).lower():
            pytest.skip(f"Desktop Tk is unavailable: {error}")
        raise

    errors = []
    worker_released = Event()
    app.tk.createcommand("bgerror", errors.append)
    app.report_callback_exception = lambda _type, error, _trace: errors.append(str(error))
    try:
        progress = ProgressBar(app, mode="indeterminate")
        progress.start()
        progress.destroy()

        app._help()
        assert app.grab_current() is None
        app.background(worker_released.wait, lambda *_: errors.append("Worker callback ran after close"))
        app.after(100, lambda: app.tk.call(app.protocol("WM_DELETE_WINDOW")))
        app.after(2000, app.quit)
        app.mainloop()

        assert app._closing
        assert not app.tk.call("after", "info")
        assert errors == []
    finally:
        app.destroy()
        worker_released.set()
