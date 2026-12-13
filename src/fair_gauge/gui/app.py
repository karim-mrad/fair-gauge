"""Offline desktop entry point for the fairness-audit workflows."""
from dataclasses import replace
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk

from fair_gauge.config import AuditConfig, GAP_INTERVAL_METHOD_LABELS, MissingDataPolicy, OUTCOME_MAPPING_LABELS
from fair_gauge.fitted_explainability import LARGE_BACKGROUND_SIZE
from fair_gauge.gui import engine_adapter as engine
from fair_gauge.gui.display import MIN_VIEWPORT, WINDOW_MARGINS, current_display, enable_monitor_dpi
from fair_gauge.gui.header_repair_view import HeaderRepairView
from fair_gauge.gui.results_view import ResultsView
from fair_gauge.gui.session import SESSION_EXTENSION, SESSION_FILE_TYPES, Session, load_session, save_session
from fair_gauge.gui.widgets import (
    BG, BLUE, BORDER, FOCUS, MUTED, NAV, NAV_MUTED, WHEEL_EVENTS, WHITE, ProgressBar, ScrollBody,
    card, configure_styles, data_table, dialog, label, message, text, wheel_direction,
)
from fair_gauge.io.loader import HeaderRepair
from fair_gauge.io.model_loader import inspect_model_details
from fair_gauge.io.validation import validate_dataset
from fair_gauge.model_runtime import runtime_for
from fair_gauge.workflows import CLASSIFIERS

STEPS = ("Open & Inspect", "Map Columns", "Review & Run", "Explore Results")
HINTS = ("Inspect your CSV", "Define roles & labels", "Validate before auditing", "Compare group outcomes")
PREVIEW_PAGE_SIZE = 100
SCALE = {"General numeric score": "score", "Probability (0–1)": "probability"}
OPERATORS = (">=", ">", "<=", "<")
LABEL_MODES = ("Labels + scores", "Labels only")
CSV_MODES = (*LABEL_MODES, "Scores only")
TRAIN_MODE = "Train a model"
IMPORT_MODE = "Import a fitted model"
MODES = (*CSV_MODES, TRAIN_MODE, IMPORT_MODE)
CONFIDENCE_CHOICES = ("90%", "95%", "99%", "Custom…")
COLUMN_FIELDS = ("prediction", "target", "score", "group1", "group2", "group3")
LABEL_FIELDS = ("positive", "negative")
FEATURE_TYPES = ("Auto", "Numeric", "Categorical")
GAP_METHODS = {label: method for method, label in GAP_INTERVAL_METHOD_LABELS.items()}
OUTCOME_MAPPINGS = {label: rule for rule, label in OUTCOME_MAPPING_LABELS.items()}
LOW_SUPPORT_CHOICES = {"Leave out of headline gaps": True, "Include in headline gaps": False}
BACKGROUND_CHOICES = {
    "Default sample (16 rows)": (16, 0, False),
    "Smaller sample (8 rows)": (8, 0, False),
    f"Larger sample ({LARGE_BACKGROUND_SIZE} rows)": (LARGE_BACKGROUND_SIZE, 0, False),
    "Alternate sample (16 rows)": (16, 1, False),
    "Held-out audit sample (16 rows)": (16, 0, True),
}
NEW_SESSION_DEFAULTS = {
    "algorithm": next(iter(CLASSIFIERS)), "holdout": "20", "model_cutoff": "",
    "train_features": "{}", "import_features": "{}", "model_path": "", "gap_method": next(iter(GAP_METHODS)),
    "review_limit_pp": "", "outcome_mapping": OUTCOME_MAPPING_LABELS["exact"],
    "low_support": next(iter(LOW_SUPPORT_CHOICES)),
    "explanation_background": next(iter(BACKGROUND_CHOICES)),
}


class FieldError(ValueError):
    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


class AuditApp(tk.Tk):
    def __init__(self) -> None:
        enable_monitor_dpi()
        ctk.deactivate_automatic_dpi_awareness()
        ctk.set_appearance_mode("light")
        super().__init__()
        self._closing = False
        self._pending_model_worker = None
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.withdraw()
        self.configure(bg=BG)
        self.session_path = None
        self.title("FairGauge")
        self.display = current_display(self)
        self.ui_scale = self.display.scale
        ctk.set_widget_scaling(self.ui_scale)
        self._fit_window()
        configure_styles(self)
        self.step = 0
        self.compact = False
        self.wide_cards = True
        self.busy = False
        self.results = ResultsView(self)
        self.defaults = {
            "mode": "Labels + scores", "prediction": "", "score": "", "target": "",
            "positive": "", "negative": "", "scale": next(iter(SCALE)), "operator": ">=",
            "cutoff": "0.5", "group1": "", "group2": "", "group3": "",
            "bins1": "", "bins2": "", "bins3": "", "missing": "error",
            "confidence": "95%", "custom": "95", "group_min": "30", "rate_min": "10",
            **NEW_SESSION_DEFAULTS,
        }
        self.form = {key: tk.StringVar(self, value) for key, value in self.defaults.items()}
        self.file_error = ""
        self._reset_dataset(None)
        self.field_widgets = {}
        self.field_errors = {}
        self.responsive = []
        self.detail_pane = None
        self._build_shell()
        self.bind("<Configure>", self._resize, add="+")
        # Closed comboboxes and tables must let the workspace route the wheel once.
        for sequence in WHEEL_EVENTS:
            shifted = sequence.replace("<", "<Shift-", 1)
            for widget_class in ("TCombobox", "Treeview"):
                self.unbind_class(widget_class, sequence)
                self.unbind_class(widget_class, shifted)
            self.bind(sequence, self._scroll, add="+")
            self.bind(shifted, self._scroll_horizontal, add="+")
        self.bind("<FocusIn>", self._reveal_focus, add="+")
        self.bind("<Escape>", lambda _event: self._close_detail(), add="+")
        self.bind_class("TButton", "<Return>", self._activate_button, add="+")
        self.bind("<Prior>", lambda event: self._page(event, -1), add="+")
        self.bind("<Next>", lambda event: self._page(event, 1), add="+")
        for variable in self.form.values():
            variable.trace_add("write", self._invalidate)
        for key in LABEL_FIELDS:
            self.form[key].trace_add("write", lambda *_, field=key: self._suggested_label_fields.discard(field))
        self.render()
        self.deiconify()
        self.after(400, self._check_display)

    def destroy(self):
        if self._closing:
            return
        self._closing = True
        if self._pending_model_worker is not None:
            self._pending_model_worker.close()
        if self.run is not None:
            self.run.audit.close()
        super().destroy()
        # Tk still has an interpreter after its last window is gone. Drop
        # monitor checks, worker polls and toolkit callbacks queued on it.
        for timer in self.tk.splitlist(self.tk.call("after", "info")):
            self.tk.call("after", "cancel", timer)

    def px(self, value):
        return round(value * self.ui_scale)

    def _fit_window(self, previous_scale=None):
        left, top, right, bottom = self.display.work
        min_width, min_height = MIN_VIEWPORT
        self.minsize(self.px(min_width), self.px(min_height))
        if self.state() in ("zoomed", "iconic"):
            return

        if previous_scale is None:
            logical_width, logical_height = 1120, 740
        else:
            logical_width = max(min_width, self.winfo_width() / previous_scale)
            logical_height = max(min_height, self.winfo_height() / previous_scale)
        width = min(self.px(logical_width), right - left - self.px(WINDOW_MARGINS[0]))
        height = min(self.px(logical_height), bottom - top - self.px(WINDOW_MARGINS[1]))

        if previous_scale is None:
            x = left + (right - left - width) // 2
            y = top + (bottom - top - height - self.px(30)) // 2
        else:
            # Keep a window dragged across monitors near its new position.
            x, y = self.winfo_x(), self.winfo_y()
            x = min(max(left, x), right - width - self.px(16))
            y = min(max(top, y), bottom - height - self.px(45))
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _check_display(self):
        if self.state() != "iconic":
            display = current_display(self)
            if display != self.display:
                previous_scale = self.ui_scale
                self.display = display
                if display.scale != previous_scale:
                    self._rescale(display.scale, previous_scale)
        self.after(400, self._check_display)

    def _rescale(self, scale, previous_scale):
        position = self.body.yview()[0]
        focused = self.focus_get()
        focused_field = next((key for key, widget in self.field_widgets.items() if widget is focused), None)
        self._close_detail()
        for frame in self.shell:
            frame.destroy()
        self.ui_scale = scale
        ctk.set_widget_scaling(scale)
        configure_styles(self)
        self._fit_window(previous_scale)
        self._build_shell()
        self.render()
        if focused_field in self.field_widgets:
            self.field_widgets[focused_field].focus_set()
        self.body.yview_moveto(position)

    def _reset_dataset(self, dataset):
        previous = getattr(self, "run", None)
        if previous is not None:
            previous.audit.close()
        self.resetting = True
        self.dataset = dataset
        self._label_source = None
        self._suggested_label_fields = set()
        self.preview_start = 0
        self.header_repair = None
        self.review_ready = False
        self.validated = None
        self.run = None
        self.stale = False
        self.advanced = False
        self.review_error = self.run_error = ""
        self.review_field = ""
        self.mapping_issue = None
        self.retention_cache = None
        self.model_artifact = None
        self.model_error = ""
        self.none = "Not selected"
        columns = list(dataset.data.columns) if dataset else []
        while self.none in columns:
            self.none += "…"
        self.options = [self.none, *columns]
        for key, value in self.defaults.items():
            self.form[key].set(value)
        for key in COLUMN_FIELDS:
            self.form[key].set(self.none)
        self.results.reset()
        self.resetting = False

    def _build_shell(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(2, weight=1)
        px = self.px
        header = tk.Frame(self, bg=WHITE, highlightthickness=1, highlightbackground=BORDER)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        mark = tk.Canvas(header, width=px(30), height=px(30), bg=WHITE, highlightthickness=0)
        mark.pack(side="left", padx=(px(20), px(12)), pady=px(9))
        mark.create_rectangle(0, 0, px(30), px(30), fill=BLUE, outline=BLUE)
        for x, height in ((8, 8), (15, 15), (22, 11)):
            mark.create_line(px(x), px(22), px(x), px(22 - height), fill=WHITE, width=px(2))
        mark.create_line(px(6), px(24), px(24), px(24), fill=WHITE)
        identity = tk.Frame(header, bg=WHITE)
        identity.pack(side="left")
        label(identity, "FairGauge", size=15, bold=True).pack(anchor="w")
        self.subtitle = label(identity, "Audit workspace", size=11, color=MUTED)
        self.subtitle.pack(anchor="w")
        self.action(header, "Help", self._help).pack(side="right", padx=(0, px(18)), pady=px(8))
        self.session_button = ttk.Menubutton(header, text="Session", direction="below")
        self.session_button.pack(side="right", padx=(0, px(8)), pady=px(8))
        self.session_menu = tk.Menu(self.session_button, tearoff=False)
        self.session_button.configure(menu=self.session_menu)
        self.session_menu.add_command(label="Open session…", command=self.open_session)
        self.session_menu.add_command(label="Save session…", command=self.save_session)
        self.session_menu.add_separator()
        self.session_menu.add_command(label="Clear setup", command=self.clear_setup)
        self.unload_csv_button = self.action(header, "Unload CSV", self.unload_csv)
        self.unload_csv_button.pack(side="right", padx=(0, px(8)), pady=px(8))

        self.rail = tk.Frame(self, bg=NAV, width=px(220))
        self.rail.pack_propagate(False)
        self.strip = tk.Frame(self, bg=NAV, height=px(48))
        self.strip.grid_propagate(False)
        self.strip.columnconfigure(0, weight=1)
        self.strip.rowconfigure(0, weight=1)
        self.strip_canvas = tk.Canvas(self.strip, bg=NAV, highlightthickness=0)
        self.strip_canvas.grid(row=0, column=0, sticky="nsew")
        strip_bar = ttk.Scrollbar(self.strip, orient="horizontal", command=self.strip_canvas.xview)
        self.strip_canvas.configure(xscrollcommand=strip_bar.set)
        self.strip_items = tk.Frame(self.strip_canvas, bg=NAV)
        self.strip_canvas.create_window(0, 0, window=self.strip_items, anchor="nw")
        self.strip_items.bind("<Configure>", lambda _e: self._size_strip(strip_bar))
        self.strip_canvas.bind("<Configure>", lambda _e: self._size_strip(strip_bar))
        for sequence in WHEEL_EVENTS:
            self.strip_canvas.bind(sequence, self._scroll_horizontal)
        strip_bar.grid(row=1, column=0, sticky="ew")

        work = tk.Frame(self, bg=BG)
        self.workspace = work
        work.grid(row=2, column=1, sticky="nsew")
        work.rowconfigure(0, weight=1)
        work.columnconfigure(0, weight=1)
        self.body = ScrollBody(work, inset=px(25))
        self.body.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(work, orient="vertical", command=self.body.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.body.configure(yscrollcommand=scrollbar.set)
        self.footer = tk.Frame(work, bg=WHITE, highlightthickness=1, highlightbackground=BORDER)
        self.footer.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.shell = (header, self.rail, self.strip, work)
        self._arrange_shell()

    def _size_strip(self, bar):
        self.strip_canvas.configure(scrollregion=self.strip_canvas.bbox("all"))
        if self.strip_items.winfo_reqwidth() > self.strip_canvas.winfo_width():
            bar.grid()
        else:
            bar.grid_remove()

    def _arrange_shell(self):
        if self.compact:
            self.rail.grid_remove()
            self.strip.grid(row=1, column=0, columnspan=2, sticky="ew")
            self.subtitle.pack_forget()
        else:
            self.strip.grid_remove()
            self.rail.grid(row=1, column=0, rowspan=2, sticky="ns")
            self.subtitle.pack(anchor="w")
        self.body.inset = self.px(18 if self.compact else 25)
        self.body.coords(self.body.window, self.body.inset, 0)
        self.body.itemconfigure(self.body.window, width=max(1, self.body.winfo_width() - 2 * self.body.inset))
        self._navigation()

    def _resize(self, event):
        if event.widget is not self:
            return
        compact = event.width <= self.px(900)
        wide_cards = event.width > self.px(990)
        if compact != self.compact:
            self._close_detail()
            self.compact = compact
            self._arrange_shell()
        if wide_cards != self.wide_cards:
            self.wide_cards = wide_cards
            self.responsive = [group for group in self.responsive if group[0].winfo_exists()]
            for group in self.responsive:
                self._layout_pair(*group)

    @staticmethod
    def _contains(parent, widget):
        while widget is not None:
            if widget is parent:
                return True
            widget = getattr(widget, "master", None)
        return False

    def _scroll(self, event):
        direction = wheel_direction(event)
        widget = event.widget
        while widget is not None:
            scroll = getattr(widget, "scroll_vertical", None)
            if scroll is not None and scroll(direction):
                return "break"
            widget = getattr(widget, "master", None)
        if self.detail_pane and self._contains(self.detail_pane, event.widget):
            self.detail_scroll.yview_scroll(2 * direction, "units")
            return "break"
        if self._contains(self.body, event.widget):
            self.body.yview_scroll(2 * direction, "units")
            return "break"
        return self._scroll_horizontal(event)

    def _scroll_horizontal(self, event):
        if self._contains(self.strip_canvas, event.widget):
            self.strip_canvas.xview_scroll(wheel_direction(event), "units")
            return "break"
        if isinstance(event.widget, ttk.Treeview):
            event.widget.xview_scroll(wheel_direction(event), "units")
            return "break"

    def _reveal_focus(self, event):
        if self._contains(self.body.inner, event.widget):
            self.body.reveal(event.widget)
        if self._contains(self.strip_items, event.widget):
            x = event.widget.winfo_rootx() - self.strip_items.winfo_rootx()
            width = self.strip_items.winfo_width()
            left = self.strip_canvas.canvasx(0)
            if x < left or x + event.widget.winfo_width() > left + self.strip_canvas.winfo_width():
                self.strip_canvas.xview_moveto(x / max(1, width))

    def _page(self, event, direction):
        if self.detail_pane and self._contains(self.detail_pane, event.widget):
            self.detail_scroll.yview_scroll(direction, "pages")
            return "break"
        if self._contains(self.body, event.widget) and not isinstance(event.widget, ttk.Treeview):
            self.body.yview_scroll(direction, "pages")
            return "break"

    @staticmethod
    def _clear(parent):
        for child in parent.winfo_children():
            child.destroy()

    def _navigation(self):
        px = self.px
        host = self.strip_items if self.compact else self.rail
        self._clear(host)
        if not self.compact:
            label(host, "YOUR WORKFLOW", size=11, bold=True, color=NAV_MUTED).pack(anchor="w", padx=px(20), pady=(px(16), px(9)))
        allowed = ((True, False, False, False) if self.header_repair else
                   (True, self.dataset is not None, self.review_ready, self.run is not None))
        for index, (name, hint) in enumerate(zip(STEPS, HINTS, strict=True)):
            current = index == self.step
            row = tk.Frame(host, bg=FOCUS if current else NAV)
            row.pack(side="left" if self.compact else "top", fill="x", padx=(px(9), px(2)) if self.compact else px(10), pady=px(4))
            done = index < self.step and allowed[index]
            title = f"{'✓' if done else index + 1}   {name}"
            if not self.compact:
                title += f"\n      {hint}"
            button = ttk.Button(row, text=title,
                                style="Current.Step.TButton" if current else "Step.TButton",
                                command=lambda step=index: self.go(step))
            button.pack(fill="x", padx=(px(3), 0))
            if not allowed[index] or self.busy:
                button.state(["disabled"])

    def _help(self):
        dialog(self.focus_get() or self, "Using FairGauge", [
            (STEPS[0], "Choose a local UTF-8 CSV. Preview the data and column profile. If headers are blank or "
             "repeated, fix them and save a cleaned copy here."),
            (STEPS[1], "Use supplied predictions or scores, train a model, or choose a trusted local .skops file. "
             "Map 1 to 3 sensitive attributes. Training requires an observed outcome."),
            (STEPS[2], "Review row exclusions and validate the setup before running the audit."),
            (STEPS[3], "Inspect group support and disparities. In Groups & intersections, select an evaluated "
             "source row to explain and save. Export the aggregate audit as JSON, PDF, or PNG charts."),
            ("Session", "Save the CSV location and your choices, then open the session to pick up where you left off. "
             "Clear setup keeps the CSV loaded. Unload CSV clears the dataset and setup."),
            ("Keyboard", "Tab moves between controls. Use arrow keys in menus and tables. Enter opens a table row. "
             "Page Up and Page Down scroll the page. Escape closes this dialog and row details."),
        ])

    def show_detail(self, invoker, title, details):
        invoker = invoker or self
        if self.compact:
            dialog(invoker, title, details)
            return
        self._close_detail()
        px = self.px
        pane = tk.Frame(self.workspace, width=px(390), bg=WHITE, highlightthickness=1,
                        highlightbackground=BORDER)
        self.detail_pane = pane
        self.detail_invoker = invoker
        pane.place(relx=1, anchor="ne", relheight=1, x=-px(15), y=0, height=-self.footer.winfo_height())
        pane.pack_propagate(False)
        title_line = tk.Frame(pane, bg=WHITE)
        title_line.pack(fill="x", padx=px(14), pady=(px(12), px(6)))
        close = self.action(title_line, "Close", self._close_detail)
        close.pack(side="right", anchor="n", padx=(px(8), 0))
        label(title_line, title, size=16, bold=True, wrap=True).pack(side="left", fill="x", expand=True)
        ttk.Separator(pane).pack(fill="x")
        area = tk.Frame(pane, bg=WHITE)
        area.pack(fill="both", expand=True)
        scroll = ScrollBody(area, background=WHITE, inset=px(14))
        bar = ttk.Scrollbar(area, orient="vertical", command=scroll.yview)
        bar.pack(side="right", fill="y")
        scroll.pack(side="left", fill="both", expand=True)
        scroll.configure(yscrollcommand=bar.set)
        self.detail_scroll = scroll
        for heading, content in details:
            text(scroll.inner, heading, bold=True, pady=(8, 2))
            text(scroll.inner, content, color=MUTED)
        close.focus_set()

    def _close_detail(self):
        if self.detail_pane is None:
            return
        self.detail_pane.destroy()
        self.detail_pane = None
        if self.detail_invoker.winfo_exists():
            self.detail_invoker.focus_set()

    @staticmethod
    def _activate_button(event):
        event.widget.invoke()
        return "break"

    def _radios(self, parent, key, choices, command=None):
        buttons = []
        for caption, value in choices:
            button = ttk.Radiobutton(parent, text=caption, value=value, variable=self.form[key], command=command)
            button.pack(anchor="w")
            if self.busy:
                button.state(["disabled"])
            buttons.append(button)

        def move(index):
            button = buttons[index % len(buttons)]
            button.focus_set()
            button.invoke()
            return "break"

        for index, button in enumerate(buttons):
            for direction in ("<Left>", "<Up>"):
                button.bind(direction, lambda _event, index=index: move(index - 1))
            for direction in ("<Right>", "<Down>"):
                button.bind(direction, lambda _event, index=index: move(index + 1))
        return buttons

    def action(self, parent, title, command, *, primary=False, enabled=True):
        return ttk.Button(parent, text=title, command=command, style="Primary.TButton" if primary else "TButton",
                          state="normal" if enabled else "disabled")

    def pair(self, parent, first_title, second_title):
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="x", pady=(0, self.px(12)))
        first, first_content = card(frame, first_title, pack=False)
        second, second_content = card(frame, second_title, pack=False)
        group = (frame, first, second)
        self.responsive.append(group)
        self._layout_pair(*group)
        return first_content, second_content

    def _layout_pair(self, frame, first, second):
        frame.columnconfigure(0, weight=1, uniform="cards" if self.wide_cards else "")
        frame.columnconfigure(1, weight=1 if self.wide_cards else 0, uniform="cards" if self.wide_cards else "")
        first.grid(row=0, column=0, sticky="nsew", padx=(0, 6) if self.wide_cards else 0,
                   pady=0 if self.wide_cards else (0, 12))
        second.grid(row=0 if self.wide_cards else 1, column=1 if self.wide_cards else 0,
                    padx=(6, 0) if self.wide_cards else 0, sticky="nsew")

    def render(self, *, keep_scroll=False):
        self._close_detail()
        position = self.body.yview()[0] if keep_scroll else 0
        self._clear(self.body.inner)
        self.field_widgets.clear()
        self.field_errors.clear()
        self.responsive = []
        page = ctk.CTkFrame(self.body.inner, fg_color="transparent")
        page.pack(fill="x", pady=(15, 12))
        text(page, f"STEP {self.step + 1} OF 4 · {STEPS[self.step].upper()}", size=11, bold=True, color=MUTED)
        (self._inspect, self._mapping, self._review, self.results.build)[self.step](page)
        setup_locked = self.busy or self.header_repair is not None
        self.session_button.state(["disabled"] if setup_locked else ["!disabled"])
        self.unload_csv_button.state(["disabled"] if setup_locked or self.dataset is None else ["!disabled"])
        for item in ("Save session…", "Clear setup"):
            self.session_menu.entryconfigure(item, state="normal" if self.dataset is not None else "disabled")
        self._navigation()
        self._footer()
        self.update_idletasks()
        self.body.yview_moveto(position)

    def heading(self, parent, title, subtitle):
        text(parent, title, size=25, bold=True)
        text(parent, subtitle, color=MUTED, pady=(0, 14))

    def _footer(self):
        self._clear(self.footer)
        if self.header_repair:
            status = "Saving cleaned CSV…" if self.busy else "Review CSV header fixes"
            actions = [("Cancel repair", self._cancel_header_repair, False, True),
                       ("Choose CSV file", self.open_csv, False, True),
                       ("Save cleaned CSV…", self.header_repair.save, True, True)]
        elif self.step == 0:
            status = "Inspect the dataset" if self.dataset else "Open a CSV to continue"
            actions = [("Choose CSV file", self.open_csv, not self.dataset, True)]
            if self.dataset:
                actions.append(("Continue to map columns", lambda: self.go(1), True, True))
        elif self.step == 1:
            status = "Define prediction inputs and groups"
            actions = [("Back to inspection", lambda: self.go(0), False, True),
                       ("Continue to review", self.continue_to_review, True, True)]
        elif self.step == 2:
            status = ("Calculating group comparisons…" if self.busy else
                      "Audit needs attention" if self.run_error else
                      "Validation complete" if self.validated else
                      "Setup needs attention" if self.review_error else "Validation required")
            actions = [("Edit setup" if self.run_error else "Back to mapping", lambda: self.go(1), False, True),
                       ("Validate setup", self.validate_setup, self.validated is None, True),
                       ("Retry audit" if self.run_error else "Run audit", self.run_audit, self.validated is not None,
                        self.validated is not None)]
        else:
            status = "Results are out of date" if self.stale else "Review group comparisons"
            can_export = not self.stale and not self.results.exporting
            actions = [("Edit setup", lambda: self.go(1), False, True),
                       ("Export charts", lambda: self.results.export("charts"), False, can_export),
                       ("Export PDF", lambda: self.results.export("pdf"), False, can_export),
                       ("Export JSON", self.results.export, True, can_export)]
        buttons = tk.Frame(self.footer, bg=WHITE)
        buttons.pack(side="right", padx=(0, self.px(10)))
        for title, command, primary, enabled in actions:
            self.action(buttons, title, command, primary=primary, enabled=enabled and not self.busy).pack(
                side="left", padx=(0, self.px(8)), pady=(self.px(10), self.px(9)))
        self.footer_actions = buttons
        label(self.footer, f"{self.step + 1} of 4 · {status}", size=12, color=MUTED).pack(side="left", padx=self.px(17))

    def go(self, step):
        if self.busy or (self.header_repair is not None and step != 0):
            return
        self.step = step
        self.render()
        if step == 1:
            self.mode_buttons[0].focus_set()
        elif step == 3:
            self.results.tab_buttons[self.results.tab].focus_set()
        elif self.header_repair:
            self._focus_footer("Save cleaned CSV…")
        else:
            self._focus_footer("Choose CSV file" if step == 0 else "Validate setup")

    def open_csv(self):
        if self.busy:
            return
        filename = filedialog.askopenfilename(parent=self, title="Open a CSV dataset",
                                              filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not filename:
            return
        try:
            inspected = engine.inspect_and_profile(Path(filename))
        except ValueError as error:
            self.file_error = str(error)
        else:
            self.file_error = ""
            if isinstance(inspected, HeaderRepair):
                self.header_repair = HeaderRepairView(self, inspected)
            else:
                self._open_dataset(inspected)
                return
        self.go(0)

    def _open_dataset(self, dataset):
        self.file_error = ""
        self._reset_dataset(dataset)
        self._set_session_path(None)
        self.go(0)

    def _cancel_header_repair(self):
        if self.busy:
            return
        self.header_repair = None
        self.file_error = ""
        self.go(0)

    def _set_session_path(self, path):
        self.session_path = path
        title = "FairGauge"
        if path is not None:
            title += f" — {path.name}"
        self.title(title)

    def clear_setup(self):
        if self.busy or self.dataset is None:
            return
        self.file_error = ""
        self._reset_dataset(self.dataset)
        self.go(min(self.step, 1))

    def unload_csv(self):
        if self.busy or self.dataset is None:
            return
        self.file_error = ""
        self._reset_dataset(None)
        self._set_session_path(None)
        self.go(0)

    def save_session(self):
        if self.busy or self.dataset is None:
            return
        default_name = self.session_path.name if self.session_path else self.dataset.path.stem + SESSION_EXTENSION
        folder = self.session_path.parent if self.session_path else self.dataset.path.parent
        filename = filedialog.asksaveasfilename(parent=self, title="Save audit session", initialfile=default_name,
                                                initialdir=folder, defaultextension=SESSION_EXTENSION,
                                                filetypes=SESSION_FILE_TYPES)
        if not filename:
            return
        settings = {key: self._get(key) for key in self.form}
        for key in COLUMN_FIELDS:
            settings[key] = self._column(key) or ""
        results = self.results.session_state() if self.run is not None and not self.stale else None
        step = self.step if results is not None else min(self.step, 2)
        snapshot = Session(self.dataset.path, settings, step, self.advanced, self.validated is not None, results)
        path = Path(filename)
        try:
            save_session(path, snapshot)
        except (OSError, ValueError) as error:
            messagebox.showerror("Session could not be saved", str(error), parent=self)
            return
        self._set_session_path(path)

    def open_session(self):
        if self.busy:
            return
        filename = filedialog.askopenfilename(parent=self, title="Open audit session", filetypes=SESSION_FILE_TYPES)
        if not filename:
            return
        path = Path(filename)
        try:
            snapshot = load_session(path)
            csv_path = snapshot.csv_path
            if not csv_path.is_file():
                filename = filedialog.askopenfilename(parent=self, title=f"Locate the session CSV ({csv_path.name})",
                                                      filetypes=[("CSV files", "*.csv")])
                if not filename:
                    return
                csv_path = Path(filename)
            dataset = engine.open_and_profile(csv_path)
            settings = self._check_session_settings(snapshot.settings, dataset)
        except (OSError, ValueError) as error:
            messagebox.showerror("Session could not be opened", str(error), parent=self)
            return

        self.file_error = ""
        self._reset_dataset(dataset)
        self._set_session_path(path)
        self.resetting = True
        try:
            for key, value in settings.items():
                self.form[key].set((value or self.none) if key in COLUMN_FIELDS else value)
        finally:
            self.resetting = False
        self.advanced = snapshot.advanced
        previous_label = snapshot.settings.get("outcome_label")
        rule = self._outcome_mapping()
        if previous_label and rule != "exact":
            field = "positive" if rule == "other_negative" else "negative"
            if previous_label != settings[field]:
                self.mapping_issue = FieldError(field, f"This session used {previous_label!r} for the observed outcome rule. "
                                                f"Review the {field} label before validating again.")
                self.go(1)
                return
        if snapshot.step >= 2 or snapshot.validated or snapshot.results is not None:
            try:
                self._config(mapping_only=True)
            except FieldError as error:
                self.mapping_issue = error
                self.go(min(snapshot.step, 1))
                return
            self.review_ready = True
        if snapshot.validated or snapshot.results is not None:
            self.go(2)
            self.validate_setup()
            if self.validated is None:
                return
            if snapshot.results is not None:
                self.run_audit(session=snapshot)
                return
        self.go(min(snapshot.step, 2))

    def _check_session_settings(self, settings, dataset):
        settings = dict(settings)
        settings.pop("outcome_label", None)
        if settings.keys() - self.form.keys() or self.form.keys() - settings.keys() - NEW_SESSION_DEFAULTS.keys():
            raise ValueError("The session does not contain a complete set of GUI settings.")
        settings = {**NEW_SESSION_DEFAULTS, **settings}
        choices = {"mode": MODES, "scale": SCALE, "operator": OPERATORS,
                   "confidence": CONFIDENCE_CHOICES, "missing": ("error", "exclude"),
                   "algorithm": CLASSIFIERS, "gap_method": GAP_METHODS, "outcome_mapping": OUTCOME_MAPPINGS,
                   "low_support": LOW_SUPPORT_CHOICES}
        if any(settings[key] not in allowed for key, allowed in choices.items()):
            raise ValueError("The session contains an unsupported option.")
        missing = sorted({settings[key] for key in COLUMN_FIELDS if settings[key]} - set(dataset.data.columns))
        for key in ("train_features", "import_features"):
            missing.extend(column for column in self._parse_feature_types(settings[key]) if column not in dataset.data)
        if missing:
            raise ValueError(f"{dataset.path.name} is missing saved columns: {', '.join(sorted(set(missing)))}.")
        return settings

    def _inspect(self, parent):
        if self.header_repair:
            if self.file_error:
                message(parent, self.file_error, "error")
            self.header_repair.build(parent)
            return
        self.heading(parent, "Inspect Your Dataset" if self.dataset else "Start With a CSV",
                     "Open a local file, check its columns, and decide which rows belong in the audit.")
        if self.file_error:
            message(parent, f"We couldn't read this file as a CSV. {self.file_error} "
                    "Check the header row and UTF-8 encoding, then choose another file.", "error")
        if self.dataset is None:
            _, empty = card(parent)
            text(empty, "▤", size=24, color=BLUE, pady=(16, 12))
            text(empty, "No CSV opened yet", size=16, bold=True)
            text(empty, "Choose a .csv file stored on your computer. The first row should contain the column names.", color=MUTED)
            self.action(empty, "Choose CSV file", self.open_csv, primary=True).pack(anchor="w", pady=(4, 15))
            message(parent, "Your CSV needs at least one column for comparing groups. You can supply predictions, "
                    "train a classifier, or score the data with a fitted model.")
            return
        profile = self.dataset.profile
        _, summary = card(parent, self.dataset.path.name)
        text(summary, f"{profile.row_count:,} source rows  ·  {profile.column_count:,} columns", color=MUTED)
        if self.dataset.repair is not None:
            repair = self.dataset.repair
            _, log = card(parent, "Header Change Log")
            text(log, f"Source file {repair.source.name}", color=MUTED)
            for change in repair.changes:
                text(log, change.description, color=MUTED)
        _, preview = card(parent, "Data Preview")
        self._data_preview(preview)
        _, columns = card(parent, "Column Profile")
        names = ["column", "inferred_type", "missing_count", "distinct_count"]
        data_table(columns, ("Column", "Inferred type", "Missing values", "Distinct values"),
                   profile.columns[names].itertuples(index=False, name=None), column_dividers=True)

    def _data_preview(self, parent):
        data = self.dataset.data
        row_count = len(data)
        toolbar = tk.Frame(parent, bg=WHITE)
        toolbar.pack(fill="x")
        row_range = label(toolbar, "", color=MUTED)
        row_range.pack(side="left")
        table = tk.Frame(parent, bg=WHITE)
        table.pack(fill="x")

        def show_page(start):
            self.preview_start = start
            end = min(start + PREVIEW_PAGE_SIZE, row_count)
            row_range.configure(text=f"Rows {start + 1:,}–{end:,} of {row_count:,}" if row_count else "No source rows.")
            if row_count > PREVIEW_PAGE_SIZE:
                previous.configure(state="normal" if start > 0 else "disabled")
                next_page.configure(state="normal" if end < row_count else "disabled")
            self._clear(table)
            rows = data.iloc[start:end].itertuples(index=False, name=None)
            data_table(table, list(data.columns), rows, column_dividers=True)

        if row_count > PREVIEW_PAGE_SIZE:
            previous = self.action(toolbar, "Previous", lambda: show_page(self.preview_start - PREVIEW_PAGE_SIZE))
            previous.pack(side="left", padx=(self.px(12), self.px(6)))
            next_page = self.action(toolbar, "Next", lambda: show_page(self.preview_start + PREVIEW_PAGE_SIZE))
            next_page.pack(side="left")
        show_page(self.preview_start)


    def _field(self, parent, key, title, *, values=None, help_text=None, changed=None):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=(0, 8))
        row.columnconfigure(1, weight=1)
        label(row, title, size=12, bold=True).grid(row=0, column=0, sticky="w", padx=(0, self.px(12)))
        variable = self.form[key]
        if values is None:
            widget = ttk.Entry(row, textvariable=variable, width=14)
        else:
            widget = ttk.Combobox(row, textvariable=variable, values=values, state="readonly", width=17)
            if changed:
                widget.bind("<<ComboboxSelected>>", lambda _e: changed())

            def clear():
                value = self.none if key in COLUMN_FIELDS else self.defaults[key]
                if variable.get() != value:
                    variable.set(value)
                    if changed:
                        changed()
                widget.focus_set()

            self.action(row, "Clear", clear, enabled=not self.busy).grid(row=0, column=2, padx=(self.px(6), 0))
        widget.grid(row=0, column=1, sticky="ew")
        if help_text:
            hint = label(row, help_text, size=12, color=MUTED, wrap=True)
            hint.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        feedback = label(row, "", size=12, color="#AA3029", wrap=True)
        feedback.grid(row=2, column=0, columnspan=3, sticky="ew")
        feedback.grid_remove()
        self.field_widgets[key] = widget
        self.field_errors[key] = feedback
        return row

    def _get(self, key):
        return self.form[key].get()

    def _invalidate(self, *_):
        if self.resetting or self.busy:
            return
        had_feedback = bool(self.review_error or self.run_error or self.validated)
        self.validated = None
        self.review_error = self.run_error = ""
        self.stale = self.run is not None
        for feedback in self.field_errors.values():
            feedback.grid_remove()
        if self.step == 1:
            self.mapping_issue = None
            if self.review_ready:
                self.review_ready = False
                self._navigation()
            self._update_rule()
        if self.step == 2:
            self.review_settings.configure(text=self._review_settings_text())
            if had_feedback:
                for panel in (self.review_status, self.review_outcome):
                    panel.pack_forget()
                    self._clear(panel)
                self._footer()

    def _mapping(self, parent):
        self.heading(parent, "Map Columns", "Choose a prediction source and identify outcomes and group attributes.")
        predictions, outcomes = self.pair(parent, "Prediction Source and Decision Rule",
                                          "Observed Outcomes and Label Semantics")
        self.mode_buttons = self._radios(predictions, "mode", [(mode, mode) for mode in MODES],
                                        lambda: self._sync_mapping(refresh_labels=True))
        self.prediction_row = self._field(predictions, "prediction", "Predicted-Label Column *", values=self.options,
                                          changed=self._label_columns_changed)
        self.score_row = self._field(predictions, "score", "Predicted Score Column *", values=self.options,
                                     help_text="Choose a numeric score for cutoff exploration or score-derived predictions.")
        self.scale_row = self._field(predictions, "scale", "Score Interpretation", values=tuple(SCALE))
        self.operator_row = self._field(predictions, "operator", "Comparison Operator", values=OPERATORS)
        self.cutoff_row = self._field(predictions, "cutoff", "Cutoff *")
        self.model_controls = ctk.CTkFrame(predictions, fg_color="transparent")
        self._build_model_controls(self.model_controls)
        self.rule_hint = text(predictions, "", color=MUTED)
        self.target_row = self._field(outcomes, "target", "Observed Outcome", values=self.options,
                                      help_text="Choose the column with what actually happened.",
                                      changed=self._outcome_mapping_changed)
        self.outcome_mapping_row = self._field(outcomes, "outcome_mapping", "Outcome Mapping Rule",
                                               values=tuple(OUTCOME_MAPPINGS), changed=self._outcome_mapping_changed)
        self.outcome_mapping_hint = label(self.outcome_mapping_row, "", size=12, color=MUTED, wrap=True)
        self.outcome_mapping_hint.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        self._field(outcomes, "positive", "Positive Label *", help_text="Enter the exact, case-sensitive value.")
        negative_row = self._field(outcomes, "negative", "Negative Label")
        self.negative_label_caption = negative_row.grid_slaves(row=0, column=0)[0]

        _, groups = card(parent, "Sensitive Attributes")
        text(groups, "Choose 1 to 3 columns to compare across groups. Selecting more than one lets you "
             "examine combinations of those groups.", color=MUTED)
        self.attribute_rows = []
        for index in range(1, 4):
            attribute = self._field(groups, f"group{index}", f"Attribute {index}" + (" *" if index == 1 else ""),
                                    values=self.options, changed=lambda i=index: self._attribute_changed(i))
            bins = self._field(groups, f"bins{index}", "Numeric Bin Edges",
                               help_text="Optional comma-separated edges covering all values. Bins include their "
                               "upper edge. The first bin also includes its lower edge.")
            self.attribute_rows.append((attribute, bins))
        self._sync_mapping()
        if self.busy:
            for widget in self.field_widgets.values():
                widget.state(["disabled"])
        if self.mapping_issue:
            issue = self.mapping_issue
            self.after_idle(lambda: self._show_field_error(issue) if self.step == 1 else None)

    def _outcome_mapping(self):
        return OUTCOME_MAPPINGS[self._get("outcome_mapping")] if self._column("target") else "exact"

    def _sync_outcome_mapping(self):
        rule = self._outcome_mapping()
        self.negative_label_caption.configure(text="Negative Label *" if rule == "other_positive" else "Negative Label")
        if not self._column("target"):
            self.outcome_mapping_row.pack_forget()
            return
        self.outcome_mapping_row.pack(fill="x", pady=(0, 8), after=self.target_row)
        if rule == "exact":
            self.outcome_mapping_hint.grid_remove()
        else:
            matched = "Positive" if rule == "other_negative" else "Negative"
            self.outcome_mapping_hint.configure(
                text=f"Match the {matched} label above exactly. Apply the rule to other nonmissing observed values."
            )
            self.outcome_mapping_hint.grid()

    def _outcome_mapping_changed(self):
        self._sync_outcome_mapping()
        self._label_columns_changed()

    def _label_columns_changed(self):
        prediction = self._column("prediction") if self._get("mode") in LABEL_MODES else None
        target = self._column("target")
        column = (target or prediction) if self._outcome_mapping() == "exact" else (prediction or target)
        if column == self._label_source:
            return
        self._label_source = column

        manual_labels = {key for key in LABEL_FIELDS if self._get(key) and key not in self._suggested_label_fields}
        suggestion = engine.suggest_labels(self.dataset, column) if column and not manual_labels else None
        for key, value in zip(LABEL_FIELDS, suggestion or ("", "")):
            if key in manual_labels:
                continue
            if value != self._get(key):
                self.form[key].set(value)
            if value:
                self._suggested_label_fields.add(key)

    def _attribute_changed(self, index):
        self.form[f"bins{index}"].set("")
        self._sync_bins()

    def _sync_bins(self):
        for index, (attribute, bins) in enumerate(self.attribute_rows, 1):
            bins.pack_forget()
            if self._column(f"group{index}"):
                bins.pack(fill="x", pady=(0, 8), after=attribute)

    def _sync_mapping(self, *, refresh_labels=False):
        mode = self._get("mode")
        for row in (self.prediction_row, self.score_row, self.scale_row, self.operator_row,
                    self.cutoff_row, self.model_controls, self.rule_hint):
            row.pack_forget()
        if mode in LABEL_MODES:
            self.prediction_row.pack(fill="x", pady=(0, 8))
        if mode in ("Scores only", "Labels + scores"):
            self.score_row.pack(fill="x", pady=(0, 8))
            self.scale_row.pack(fill="x", pady=(0, 8))
        if mode == "Scores only":
            self.operator_row.pack(fill="x", pady=(0, 8))
            self.cutoff_row.pack(fill="x", pady=(0, 8))
        if mode not in CSV_MODES:
            self._show_model_controls(mode)
            self.model_controls.pack(fill="x")
        self.rule_hint.pack(fill="x")
        self._sync_outcome_mapping()
        if refresh_labels:
            self._label_columns_changed()
        self._update_rule()
        self._sync_bins()

    def _update_rule(self):
        mode = self._get("mode")
        rule = "Supplied labels determine the baseline when a prediction column is selected."
        if mode == "Scores only":
            rule = (f"Predict {self._get('positive') or 'the positive label'} when "
                    f"{self._column('score') or 'the selected score'} {self._get('operator')} {self._get('cutoff')}.")
        elif mode == TRAIN_MODE:
            rule = "The audit uses only held-out rows. Selected inputs are fitted on training rows."
        elif mode == IMPORT_MODE:
            rule = "The fitted model scores the retained evaluation rows using its original feature names and order."
        self.rule_hint.configure(text=rule)

    @staticmethod
    def _parse_feature_types(value):
        choices = json.loads(value)
        if not isinstance(choices, dict) or any(
            kind not in ("auto", "numeric", "categorical") for kind in choices.values()
        ):
            raise ValueError("The session contains invalid feature type settings.")
        return choices

    def _build_model_controls(self, parent):
        self.training_fields = ctk.CTkFrame(parent, fg_color="transparent")
        self._field(self.training_fields, "algorithm", "Classifier", values=tuple(CLASSIFIERS))
        self._field(self.training_fields, "holdout", "Held-Out Rows (%)")
        self.import_fields = ctk.CTkFrame(parent, fg_color="transparent")
        self.feature_fields = ctk.CTkFrame(parent, fg_color="transparent")
        for container, key, title, choose in (
            (self.import_fields, "model_path", "Choose trusted .skops file…", self._choose_model),
            (self.feature_fields, "features", "Features…", self._choose_features),
        ):
            container.columnconfigure(0, weight=1)
            button = self.action(container, title, choose, enabled=not self.busy)
            button.grid(row=0, column=0, sticky="w", pady=(0, 4))
            feedback = label(container, "", color="#AA3029", wrap=True)
            feedback.grid(row=2, column=0, sticky="ew")
            feedback.grid_remove()
            self.field_widgets[key] = button
            self.field_errors[key] = feedback
        self.model_name = label(self.import_fields, "", color=MUTED, wrap=True)
        self.model_name.grid(row=1, column=0, sticky="ew")
        self.feature_summary = label(self.feature_fields, "", color=MUTED, wrap=True)
        self.feature_summary.grid(row=1, column=0, sticky="ew")
        self.model_cutoff_row = self._field(
            parent, "model_cutoff", "Probability Cutoff",
            help_text="Optional. Enter 0 to 1 to predict the positive class at or above the cutoff. "
                      "Leave blank to use the classifier’s labels.",
        )
        self.background_row = self._field(
            parent, "explanation_background", "Explanation Background", values=tuple(BACKGROUND_CHOICES),
            help_text="Reproducibly sample up to the selected number of real rows. The default pool is training "
                      "rows for a trained model or retained audit rows for an imported model. Predictions are unchanged.",
        )

    def _show_model_controls(self, mode):
        for row in (self.training_fields, self.import_fields, self.feature_fields,
                    self.model_cutoff_row, self.background_row):
            row.pack_forget()
        fields = self.training_fields if mode == TRAIN_MODE else self.import_fields
        fields.pack(fill="x", pady=(0, 8))
        self.feature_fields.pack(fill="x", pady=(0, 8))
        self.model_cutoff_row.pack(fill="x", pady=(0, 8))
        choices = tuple(name for name, (_, _, held_out) in BACKGROUND_CHOICES.items() if mode == TRAIN_MODE or not held_out)
        self.field_widgets["explanation_background"].configure(values=choices)
        if self._get("explanation_background") not in choices:
            self.form["explanation_background"].set(choices[0])
        self.background_row.pack(fill="x", pady=(0, 8))
        if mode == IMPORT_MODE:
            artifact = self.model_artifact
            saved_path = self._get("model_path")
            self.model_name.configure(text=(
                "Checking model file…" if self.busy else self.model_error or
                (f"{artifact.path.name} · scikit-learn {artifact.sklearn_version}"
                 if artifact and artifact.sklearn_version else artifact.path.name if artifact else
                 f"Review and reselect {Path(saved_path).name} for this session." if saved_path else
                 "Choose a fitted model from a source you trust.")
            ))
        key = "train_features" if mode == TRAIN_MODE else "import_features"
        choices = self._parse_feature_types(self._get(key))
        summary = ", ".join(choices)
        self.feature_summary.configure(text=summary or (
            "Choose inputs for the classifier." if mode == TRAIN_MODE else
            "Use automatic types or override the types of fitted inputs."
        ))

    def _choose_features(self):
        if self.busy or self.dataset is None or self._get("mode") in CSV_MODES:
            return
        training = self._get("mode") == TRAIN_MODE
        key = "train_features" if training else "import_features"
        choices = self._parse_feature_types(self._get(key))
        default = "Skip" if training else "Auto"
        options = (default, *FEATURE_TYPES) if training else FEATURE_TYPES
        window = tk.Toplevel(self, bg=WHITE)
        window.title("Model Features")
        window.geometry(f"{self.px(510)}x{self.px(410)}")
        window.transient(self)
        text(window, "Choose training inputs. Include sensitive attributes only if intended." if training else
             "Set type overrides only for columns expected by the fitted model.", color=MUTED)
        area = tk.Frame(window, bg=WHITE)
        area.pack(fill="both", expand=True)
        scroll = ScrollBody(area, background=WHITE, inset=self.px(12))
        bar = ttk.Scrollbar(area, orient="vertical", command=scroll.yview)
        scroll.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        scroll.pack(side="left", fill="both", expand=True)
        scroll.inner.columnconfigure(0, weight=1)
        fields = {}
        target = self._column("target")
        for index, column in enumerate(name for name in self.dataset.data if name != target):
            label(scroll.inner, column, wrap=True).grid(row=index, column=0, sticky="ew", pady=3)
            menu = ttk.Combobox(scroll.inner, values=options, state="readonly", width=13)
            menu.set(choices.get(column, default).capitalize())
            menu.grid(row=index, column=1, padx=self.px(6), pady=3, sticky="e")
            fields[column] = menu

        invoker = self.field_widgets["features"]

        def close():
            window.destroy()
            if invoker.winfo_exists():
                invoker.focus_set()

        def save():
            selected = {column: menu.get().lower() for column, menu in fields.items() if menu.get() != default}
            self.form[key].set(json.dumps(selected))
            self._show_model_controls(self._get("mode"))
            close()

        button = self.action(window, "Use features", save, primary=True)
        button.pack(anchor="e", padx=self.px(12), pady=self.px(8))
        window.protocol("WM_DELETE_WINDOW", close)
        window.bind("<Escape>", lambda _event: close())
        window.bind("<MouseWheel>", lambda event: scroll.yview_scroll(wheel_direction(event), "units"))
        window.update_idletasks()
        window.grab_set()
        next(iter(fields.values()), button).focus_set()

    def _choose_model(self):
        if self.busy or self.dataset is None or self._get("mode") != IMPORT_MODE:
            return
        filename = filedialog.askopenfilename(parent=self, title="Choose a fitted model from a trusted source",
                                              filetypes=[("skops models", "*.skops")])
        if not filename:
            return
        path = Path(filename).resolve()
        self.busy = True
        self.model_error = ""
        self.render(keep_scroll=True)

        def finished(inspection, error):
            self.busy = False
            if error is not None:
                self.model_error = str(error)
            else:
                types = inspection.extra_types
                review = ("\n\nReview each additional type before approving this model:\n" + "\n".join(types)
                          if types else "")
                if messagebox.askyesno("Trust fitted model?", f"Use {path.name} from a source you trust?{review}", parent=self):
                    self.model_artifact = engine.ModelArtifact(path, inspection.digest, types, inspection.sklearn_version)
                    if self._get("model_path") == str(path):
                        self._invalidate()
                    else:
                        self.form["model_path"].set(str(path))
            self.render(keep_scroll=True)
            self.field_widgets["model_path"].focus_set()

        def inspect():
            inspection = inspect_model_details(path)
            runtime_for(inspection.sklearn_version)
            return inspection

        self.background(inspect, finished)

    def _column(self, key):
        value = self._get(key)
        return value if value and value != self.none else None

    def _number(self, key, title, convert):
        try:
            return convert(self._get(key))
        except ValueError as error:
            raise FieldError(key, f"Enter a valid {title}.") from error

    def _config(self, *, mapping_only=False):
        mode = self._get("mode")
        prediction = self._column("prediction") if mode in LABEL_MODES else None
        score = self._column("score") if mode in ("Scores only", "Labels + scores") else None
        if mode in LABEL_MODES and prediction is None:
            raise FieldError("prediction", "Choose the column containing predicted labels.")
        if mode in ("Scores only", "Labels + scores") and score is None:
            raise FieldError("score", "Choose a numeric score column.")
        target = self._column("target")
        outcome_mapping = self._outcome_mapping()
        positive, negative = self._get("positive"), self._get("negative") or None
        if outcome_mapping == "other_positive" and negative is None:
            raise FieldError("negative", "Enter the Negative label used by the observed outcome rule.")
        if not positive:
            raise FieldError("positive", "Enter the case-sensitive label that represents the positive class.")
        if positive == negative:
            raise FieldError("negative", "The positive and negative labels must be distinct.")
        columns = {}
        for key, column in [("prediction", prediction), ("score", score), ("target", target),
                            *((f"group{i}", self._column(f"group{i}")) for i in range(1, 4))]:
            if column is None:
                continue
            if column in columns.values():
                raise FieldError(key, f"Choose a different column. {column!r} already has a mapped role.")
            columns[key] = column
        if "group1" not in columns:
            raise FieldError("group1", "Choose at least one sensitive attribute.")
        groups = [column for key, column in columns.items() if key.startswith("group")]
        config = dict(target_column=target, prediction_column=prediction, score_column=score,
                      positive_label=positive, negative_label=negative, sensitive_columns=groups,
                      outcome_mapping=outcome_mapping,
                      score_scale=SCALE[self._get("scale")] if score else "score")
        if mode == "Scores only":
            config.update(score_cutoff=self._number("cutoff", "numeric cutoff", float), score_operator=self._get("operator"))
        model = self._model_settings()
        if mode == TRAIN_MODE:
            config["feature_columns"] = list(model.feature_types)
        try:
            result = AuditConfig(**config)
        except ValueError as error:
            raise FieldError("cutoff", str(error)) from error
        for index in range(1, 4):
            key = f"bins{index}"
            column = columns.get(f"group{index}")
            if column in ("y_true", "y_pred", "y_score"):
                raise FieldError(f"group{index}", f"{column!r} is reserved by the audit engine. Use a different header for this group.")
            if column and self._get(key).strip():
                try:
                    edges = [float(value) for value in self._get(key).split(",")]
                    result = replace(result, sensitive_bins={**result.sensitive_bins, column: edges})
                except ValueError as error:
                    raise FieldError(key, f"Enter at least two increasing, finite bin edges for {column!r}.") from error
        if mapping_only:
            return result

        confidence = (self._number("custom", "confidence percentage", float) if self._get("confidence") == "Custom…"
                      else float(self._get("confidence").removesuffix("%")))
        if not 50 <= confidence <= 99.9:
            raise FieldError("custom", "Enter a confidence percentage between 50 and 99.9.")
        group_min = self._number("group_min", "group-size threshold", int)
        rate_min = self._number("rate_min", "metric-denominator threshold", int)
        if group_min < 1:
            raise FieldError("group_min", "Enter a positive group-size threshold.")
        if rate_min < 1:
            raise FieldError("rate_min", "Enter a positive metric-denominator threshold.")
        review_limit = None
        if self._get("review_limit_pp").strip():
            review_limit = self._number("review_limit_pp", "fairness review limit", float)
            if not 0 <= review_limit <= 100:
                raise FieldError("review_limit_pp", "Enter a fairness review limit between 0 and 100 percentage points.")
        return replace(result, confidence_level=confidence / 100, min_group_size=group_min,
                       min_metric_denominator=rate_min, gap_interval_method=GAP_METHODS[self._get("gap_method")],
                       exclude_low_support=LOW_SUPPORT_CHOICES[self._get("low_support")],
                       review_limit_pp=review_limit,
                       missing_data=MissingDataPolicy(missing_required=self._get("missing")))

    def _model_settings(self):
        mode = self._get("mode")
        if mode in CSV_MODES:
            return None
        cutoff = self._number("model_cutoff", "probability cutoff", float) if self._get("model_cutoff").strip() else None
        if cutoff is not None and not 0 <= cutoff <= 1:
            raise FieldError("model_cutoff", "Enter a probability cutoff between 0 and 1.")
        choice = BACKGROUND_CHOICES.get(self._get("explanation_background"))
        if choice is None or (choice[2] and mode != TRAIN_MODE):
            raise FieldError("explanation_background", "Choose a background sample available for this model.")
        background = dict(zip(("background_size", "background_seed_offset", "background_from_audit"), choice, strict=True))
        if mode == TRAIN_MODE:
            target = self._column("target")
            if target is None:
                raise FieldError("target", "Choose the observed outcome column to train a model.")
            features = self._parse_feature_types(self._get("train_features"))
            if not features:
                raise FieldError("features", "Choose one or more inputs for the classifier.")
            if target in features:
                raise FieldError("features", "Remove the observed outcome from the model features.")
            holdout = self._number("holdout", "held-out percentage", float)
            if not 0 < holdout < 100:
                raise FieldError("holdout", "Enter a held-out percentage greater than 0 and less than 100.")
            return engine.ModelSettings(features, cutoff, self._get("algorithm"), holdout / 100, **background)
        if self.model_artifact is None:
            raise FieldError("model_path", "Choose and approve a trusted fitted .skops model for this session.")
        features = self._parse_feature_types(self._get("import_features"))
        return engine.ModelSettings(features, cutoff, artifact=self.model_artifact, **background)

    def _show_field_error(self, error):
        for widget in self.field_errors.values():
            widget.grid_remove()
        feedback = self.field_errors.get(error.field)
        if feedback:
            feedback.configure(text=str(error))
            feedback.grid()
        widget = self.field_widgets.get(error.field)
        if widget:
            self.update_idletasks()
            widget.focus_set()
            self.body.reveal(feedback or widget)

    def continue_to_review(self):
        try:
            self._config(mapping_only=True)
        except FieldError as error:
            self._show_field_error(error)
            return
        self.mapping_issue = None
        self.review_ready = True
        self.go(2)

    def _retention(self, mapping):
        if self.retention_cache is None or self.retention_cache[0] != mapping:
            self.retention_cache = mapping, engine.preview_retention(
                self.dataset, mapping, require_prediction=self._get("mode") in CSV_MODES,
            )
        return self.retention_cache[1]


    def _review(self, parent):
        self.heading(parent, "Review Before You Run",
                     "Confirm the prediction rule, row exclusions, confidence level, and support thresholds.")
        self.review_outcome = ctk.CTkFrame(parent, fg_color="transparent")
        if self.busy:
            message(self.review_outcome, "Calculating group comparisons…")
            progress = ProgressBar(self.review_outcome, mode="indeterminate", progress_color=BLUE)
            progress.pack(fill="x", pady=(0, 12))
            progress.start()
        if self.review_error and self.review_field == "mapping":
            message(self.review_outcome, self.review_error + " Use Back to mapping to adjust the selected inputs.", "error")
        if self.validated:
            metadata = self.validated[2].metadata
            confidence = self.validated[1].confidence_level
            message(self.review_outcome, f"Validation complete. {metadata['included_rows']:,} rows will be analyzed; "
                    f"{len(metadata['excluded_rows']):,} excluded. Confidence: {confidence * 100:g}%.", "success")
            if mapping := metadata.get("outcome_mapping"):
                _, outcome = card(self.review_outcome, "Observed Outcome Mapping")
                matched, fallback = ("Positive", "Negative") if mapping["rule"] == "other_negative" else ("Negative", "Positive")
                counts = mapping["fallback_counts"]
                text(outcome, f"{mapping['matched_rows']:,} rows matched {mapping['label']!r} → {matched}")
                text(outcome, f"{sum(counts.values()):,} other nonmissing rows → {fallback}")
                if counts:
                    data_table(outcome, ("Observed value", f"Rows assigned to {fallback}"),
                               [(repr(value), count) for value, count in counts.items()], numeric=(1,))
        if self.run_error:
            message(self.review_outcome, f"The audit could not finish. Retry the audit or edit the setup. {self.run_error}", "error")
        if self.review_outcome.winfo_children():
            self.review_outcome.pack(fill="x")

        config = self._config(mapping_only=True)
        retention = self._retention(config)
        summary, counts = self.pair(parent, "Configuration Summary", "Row Retention Preview")
        model = self._model_settings()
        if model is None:
            rule = (f"Use supplied labels in {config.prediction_column!r} as the baseline."
                    if config.prediction_column else f"Predict {config.positive_label!r} when "
                    f"{config.score_column} {config.score_operator} {config.score_cutoff:g}.")
        else:
            source = (f"Use {model.artifact.path.name} to score retained rows." if model.artifact else
                      f"Train {model.algorithm} with {model.held_out_fraction:.0%} held out for the audit.")
            cutoff = (f"Positive class at probability ≥ {model.cutoff:g}." if model.cutoff is not None else
                      "Use the classifier’s predicted labels.")
            rule = f"{source} {cutoff}"
        settings = [
            ("Prediction rule", rule),
            ("Score", "Positive-class probability" if model else
             f"{config.score_column} · {self._get('scale')}" if config.score_column else "Not selected"),
            ("Observed outcome", config.target_column or "Not selected"),
            ("Positive / negative", f"{config.positive_label!r} / " +
             (repr(config.negative_label) if config.negative_label is not None else "Infer from the data")),
            ("Sensitive attributes", " · ".join(config.sensitive_columns)),
        ]
        if model:
            settings.append(("Explanation background", self._get("explanation_background")))
        if config.outcome_mapping != "exact":
            settings.insert(3, ("Outcome mapping", f"{config.outcome_match_label!r} · "
                                f"{OUTCOME_MAPPING_LABELS[config.outcome_mapping]}"))
        settings.extend((f"Bins for {name}", ", ".join(map(str, edges))) for name, edges in config.sensitive_bins.items())
        for key, value in settings:
            line = ctk.CTkFrame(summary, fg_color="transparent")
            line.pack(fill="x", pady=3)
            line.columnconfigure(1, weight=1)
            label(line, key, size=12, color=MUTED, width=108).grid(row=0, column=0, sticky="nw", padx=(0, 6))
            label(line, value, bold=True, wrap=True).grid(row=0, column=1, sticky="ew")
        self.review_settings = text(summary, self._review_settings_text(), color=MUTED, pady=(7, 0))
        source = self.dataset.profile.row_count
        text(counts, f"{source:,} source rows  ·  {retention.affected:,} affected rows", size=16, bold=True)
        bar = ProgressBar(counts, height=8, corner_radius=3,
                                 fg_color="#F1BE6A" if retention.affected else BORDER,
                                 progress_color=BLUE)
        bar.pack(fill="x", pady=(3, 4))
        bar.set((source - retention.affected) / source)
        retained = f"{source - retention.affected:,} retained after required-value exclusions"
        if self._get("mode") == TRAIN_MODE:
            retained += " · before splitting into training and held-out rows"
        text(counts, retained, color=MUTED)
        if retention.affected:
            data_table(counts, ("Exclusion reason", "Affected rows"), retention.reasons.most_common(), numeric=(1,))
            text(counts, "A row can have several reasons. The affected total counts each row once.", color=MUTED)
        if retention.missing_optional_scores:
            text(counts, f"{retention.missing_optional_scores:,} otherwise eligible rows lack optional scores. "
                 "They remain eligible for the supplied-label baseline.", color=MUTED)

        _, missing = card(parent, "Missing Required Values")
        text(missing, "Review which rows and groups are affected before excluding rows from the audit.", color=MUTED)
        stop, _exclude = self._radios(missing, "missing", [
            ("Stop until missing values are fixed", "error"),
            (f"Exclude affected rows ({retention.affected:,})", "exclude"),
        ])
        self.field_widgets["missing"] = stop
        self.review_status = ctk.CTkFrame(missing, fg_color="transparent")
        if self.review_error and self.review_field == "missing":
            message(self.review_status, self.review_error, "error")
            self.review_status.pack(fill="x", pady=(2, 0))
        if retention.affected:
            text(missing, "Group impact if affected rows are excluded", size=13, bold=True, pady=(7, 2))
            impact = retention.preview.group_impact
            data_table(missing, ("Sensitive attribute", "Source group", "Before", "Excluded", "After"),
                       [(item.column, item.group if item.group is not None else "(missing membership)",
                         item.before, item.excluded, item.after)
                        for item in impact.itertuples() if item.excluded], numeric=(2, 3, 4))

        _, settings_card = card(parent, "Confidence and Reliability")
        self._field(settings_card, "confidence", "Confidence Level", values=CONFIDENCE_CHOICES,
                    help_text="Wilson intervals for proportions.", changed=self._show_custom)
        self.custom_row = self._field(settings_card, "custom", "Custom Confidence (%)", help_text="Enter 50% to 99.9%.")
        self._show_custom()
        self.action(settings_card, "Hide advanced settings" if self.advanced else "Show advanced settings",
                    self._toggle_advanced, enabled=not self.busy).pack(anchor="w", pady=3)
        if self.advanced:
            self._field(settings_card, "group_min", "Small-Group Warning Threshold",
                        help_text="Warn below this group row count.")
            self._field(settings_card, "rate_min", "Metric-Denominator Warning Threshold",
                        help_text="Warn below this metric’s relevant row count.")
            self._field(settings_card, "gap_method", "Overall Gap Intervals", values=tuple(GAP_METHODS))
            self._field(settings_card, "low_support", "Rates Below the Denominator Threshold",
                        values=tuple(LOW_SUPPORT_CHOICES),
                        help_text="Rates on very few cases can make the highest-minus-lowest gap look larger "
                                  "than it is. When left out, the gap over every group is still shown.")
            self._field(settings_card, "review_limit_pp", "Fairness Review Limit (Percentage Points)",
                        help_text="Optional. Compare group rate gaps with this limit in the plain-language summary.")
        if self.busy:
            for widget in self.field_widgets.values():
                widget.state(["disabled"])

    def _review_settings_text(self):
        confidence = self._get("confidence")
        if confidence == "Custom…":
            confidence = f"{self._get('custom') or '?'}%"
        policy = "Exclude affected rows" if self._get("missing") == "exclude" else "Stop on missing required values"
        return (f"{policy}\n{confidence} confidence · Group warning below {self._get('group_min') or '?'} "
                f"· Denominator warning below {self._get('rate_min') or '?'}")

    def _show_custom(self):
        self.custom_row.pack_forget()
        if self._get("confidence") == "Custom…":
            confidence_row = self.field_widgets["confidence"].master
            self.custom_row.pack(fill="x", pady=(0, 8), after=confidence_row)

    def _toggle_advanced(self):
        self.advanced = not self.advanced
        self.render(keep_scroll=True)
        if self.advanced:
            widget = self.field_widgets["group_min"]
            widget.focus_set()
            self.body.reveal(widget)

    def validate_setup(self):
        if self.busy or self.dataset is None:
            return
        self.review_error = self.run_error = ""
        self.validated = None
        try:
            config = self._config()
            retention = self._retention(self._config(mapping_only=True))
            if retention.affected and config.missing_data.missing_required == "error":
                raise FieldError("missing", f"{retention.affected:,} rows have missing values in mapped required fields. "
                                 "Fix the CSV or choose “Exclude affected rows,” then validate again.")
            if retention.preview.errors:
                raise FieldError("missing", " ".join(retention.preview.errors))
            checked = validate_dataset(self.dataset.data, config, require_prediction=self._get("mode") in CSV_MODES)
        except ValueError as error:
            self.review_field = error.field if isinstance(error, FieldError) else "mapping"
            self.review_error = str(error)
            if self.review_field in ("group_min", "rate_min", "review_limit_pp"):
                self.advanced = True
            if self.review_field == "mapping":
                self.mapping_issue = self._mapping_validation_issue(config, self.review_error)
            self.render(keep_scroll=self.review_field != "mapping")
            self._show_field_error(FieldError(self.review_field, self.review_error))
            if self.review_field == "missing":
                self.body.reveal(self.review_status)
            return
        self.validated = (self.dataset, config, checked)
        self.render()
        self._focus_footer("Run audit")

    def _mapping_validation_issue(self, config, reason):
        # The validator exposes a ValueError with a column name for invalid scores and bins.
        if config.score_column and repr(config.score_column) in reason:
            return FieldError("score", reason)
        for index in range(1, 4):
            column = self._column(f"group{index}")
            if column in config.sensitive_bins and repr(column) in reason:
                return FieldError(f"bins{index}", reason)
        return FieldError("positive", reason)

    def _focus_footer(self, title):
        for widget in self.footer_actions.winfo_children():
            if isinstance(widget, ttk.Button) and widget.cget("text") == title:
                widget.focus_set()
                break

    def run_audit(self, *, session=None):
        if self.busy or self.validated is None:
            return
        dataset, config, checked = self.validated
        try:
            current = self._config()
            model = self._model_settings()
        except FieldError:
            self.validate_setup()
            return
        if dataset is not self.dataset or current != config:
            self.validate_setup()
            return
        self.busy = True
        self.run_error = ""
        self.render()
        if model:
            task = lambda: engine.run_model_engine(
                dataset, config, model, on_worker_start=self._track_model_worker,
            )
        else:
            task = lambda: engine.run_existing_engine(dataset, config, checked)
        self.background(task,
                        lambda result, error: self._audit_finished(result, error, session=session))

    def _track_model_worker(self, worker):
        """Keep an import in progress available for window shutdown."""
        self._pending_model_worker = worker
        if self._closing:
            worker.close()

    def background(self, task, complete):
        """Poll results on Tk's thread. Workers never read or update widgets."""
        queue = Queue()

        def work():
            try:
                result = task()
                if self._closing and isinstance(result, engine.CompletedAudit):
                    result.audit.close()
                else:
                    queue.put((result, None))
            except Exception as error:
                queue.put((None, error))

        def poll():
            try:
                result, error = queue.get_nowait()
            except Empty:
                self.after(50, poll)
                return
            complete(result, error)

        Thread(target=work, daemon=True).start()
        self.after(50, poll)

    def _audit_finished(self, result, error, *, session=None):
        self._pending_model_worker = None
        self.busy = False
        if error is not None:
            self.run_error = str(error)
            self.render()
            self._focus_footer("Retry audit")
            return
        if self.run is not None:
            self.run.audit.close()
        self.run = result
        self.stale = False
        self.results.reset()
        if session is None:
            self.go(3)
        else:
            applied = self.results.restore_session_state(session.results)
            self.go(session.step)
            if applied is not None:
                self.results.explore(*applied)


def main() -> None:
    """Open the FairGauge desktop window."""
    app = AuditApp()
    try:
        app.mainloop()
    finally:
        app.destroy()


if __name__ == "__main__":
    main()
