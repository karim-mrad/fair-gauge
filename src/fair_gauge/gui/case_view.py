"""Browse audited cases and inspect one baseline prediction at a time."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from pandas import isna

from fair_gauge.gui.presentation import technical_text
from fair_gauge.gui.widgets import BG, INK, MUTED, WHITE, card, data_table, label, message, text, wheel_direction


OUTCOMES = {
    "All cases": None,
    "False negatives": (1, 0),
    "False positives": (0, 1),
    "True positives": (1, 1),
    "True negatives": (0, 0),
}
PAGE_SIZE = 25
AUDIT_BACKGROUND = "Audit background"
REFERENCE_GROUP = "Reference group"
REFERENCE_CASES = "Specific reference cases"


class CaseView:
    def __init__(self, app):
        self.app = app
        self.source_row = tk.StringVar(app)
        self.background_choice = tk.StringVar(app)
        self.reference_group = tk.StringVar(app)
        self.reference_rows = tk.StringVar(app)

    def reset(self):
        self.source_row.set("")
        self.background_choice.set(AUDIT_BACKGROUND)
        self.reference_group.set("")
        self.reference_rows.set("")
        self.background_controls = ()
        self.group = 0
        self.columns = ()
        self.outcome = "All cases"
        self.page = 0
        self.pending = None
        self.explanation = None
        self.error = ""
        self.notice = ""
        self.evidence = None

    def build(self, parent, columns, groups):
        if self.columns != columns:
            self.columns, self.group, self.page = columns, 0, 0
            self.reference_group.set("")
        if self.app.stale:
            return

        _, panel = card(parent, "Explain an Audited Row")
        text(panel, "Select a case below or enter its source row number. Row numbers start at 1 after the CSV header. "
             "Explanations use the baseline prediction for that row.", color=MUTED)
        rows = self.app.run.rows
        filters = tk.Frame(panel, bg=WHITE)
        filters.pack(fill="x")
        groups = [group.group_values for group in groups]
        names = ["All groups", *(" · ".join(f"{key} = {value}" for key, value in group.items()) for group in groups)]
        if len(set(names)) != len(names):
            names = [names[0], *(f"{index}. {name}" for index, name in enumerate(names[1:], 1))]
        group = self._picker(filters, "Cases in Group", names)
        group.current(self.group)
        group.bind("<<ComboboxSelected>>", lambda _event: self._filter(group=group.current()))
        if "y_true" in rows:
            outcome = self._picker(filters, "Prediction Outcome", tuple(OUTCOMES))
            outcome.set(self.outcome)
            outcome.bind("<<ComboboxSelected>>", lambda _event: self._filter(outcome=outcome.get()))
        self.group_values = groups
        self.browser = tk.Frame(panel, bg=WHITE)
        self.browser.pack(fill="x")
        self._draw_rows()

        self.background_controls = ()
        if self.app.run.audit.model is not None:
            self.reference_groups = dict(zip(names[1:], groups, strict=True))
            self._build_background_picker(panel)

        controls = tk.Frame(panel, bg=WHITE)
        controls.pack(fill="x", pady=(3, 0))
        label(controls, "Source Row Number", size=12, bold=True).pack(side="left")
        entry = ttk.Entry(controls, textvariable=self.source_row, width=10)
        entry.pack(side="left", padx=8)
        entry.bind("<Return>", lambda _event: self.explain())
        self.explain_button = self.app.action(
            controls, "Explain this row", self.explain, primary=True, enabled=self.pending is None,
        )
        self.explain_button.pack(side="left")
        self.evidence = tk.Frame(parent, bg=BG)
        self.evidence.pack(fill="x")
        self._refresh_evidence()

    def _build_background_picker(self, parent):
        panel = tk.Frame(parent, bg=WHITE)
        panel.pack(fill="x", pady=(6, 4))
        choice = self._picker(panel, "Local Explanation Background", (AUDIT_BACKGROUND, REFERENCE_GROUP, REFERENCE_CASES),
                              width=190)
        choice.configure(textvariable=self.background_choice)

        group_frame = tk.Frame(panel, bg=WHITE)
        group = self._picker(group_frame, "Reference Group", tuple(self.reference_groups), width=190)
        group.configure(textvariable=self.reference_group)
        text(group_frame, "Samples evaluated rows from this group using the audit’s sample size and seed.", color=MUTED)

        rows_frame = tk.Frame(panel, bg=WHITE)
        field = tk.Frame(rows_frame, bg=WHITE)
        field.pack(fill="x")
        label(field, "Reference Source Rows", size=12, bold=True, width=190).pack(side="left")
        rows = ttk.Entry(field, textvariable=self.reference_rows)
        rows.pack(side="left", fill="x", expand=True)
        rows.bind("<Return>", lambda _event: self.explain())
        text(rows_frame, "Enter audited source row numbers separated by commas, such as 2, 7, 14.", color=MUTED)

        def show_choice(_event=None):
            group_frame.pack_forget()
            rows_frame.pack_forget()
            selected = self.background_choice.get()
            if selected == REFERENCE_GROUP:
                group_frame.pack(fill="x")
            elif selected == REFERENCE_CASES:
                rows_frame.pack(fill="x")

        choice.bind("<<ComboboxSelected>>", show_choice)
        show_choice()
        self.background_controls = (choice, group, rows)

    @staticmethod
    def _picker(parent, title, choices, *, width=120):
        frame = tk.Frame(parent, bg=WHITE)
        frame.pack(fill="x", pady=(0, 5))
        label(frame, title, size=12, bold=True, width=width).pack(side="left")
        picker = ttk.Combobox(frame, values=choices, width=24, state="readonly")
        picker.pack(side="left", fill="x", expand=True)
        return picker

    def _filter(self, *, group=None, outcome=None):
        if group is not None:
            self.group = group
        if outcome is not None:
            self.outcome = outcome
        self._set_page(0)

    def _set_page(self, page):
        self.page = page
        self._draw_rows()

    def _draw_rows(self):
        self.app._clear(self.browser)
        run = self.app.run
        rows = run.rows
        if self.group:
            for column, value in self.group_values[self.group - 1].items():
                rows = rows.loc[rows[column].eq(value)]
        outcome = OUTCOMES[self.outcome]
        if outcome is not None:
            observed, predicted = outcome
            rows = rows.loc[rows["y_true"].eq(observed) & rows["y_pred"].eq(predicted)]
        if rows.empty:
            message(self.browser, "No audited rows match these filters.")
            return

        start = self.page * PAGE_SIZE
        page = rows.iloc[start:start + PAGE_SIZE]
        labels = run.baseline.metadata["labels"]
        values = (labels["negative"], labels["positive"])
        headings = ["Source row", "Prediction"]
        columns = ["y_pred"]
        if "y_true" in page:
            headings.append("Observed")
            columns.append("y_true")
        if "y_score" in page:
            headings.append("Probability" if run.config.score_scale == "probability" else "Score")
            columns.append("y_score")

        def display(column, value):
            if isna(value):
                return "—"
            return f"{value:.6g}" if column == "y_score" else str(values[int(value)])

        source_ids = page.index.tolist()
        data = [(row[0], *(display(column, value) for column, value in zip(columns, row[1:], strict=True)))
                for row in page[columns].itertuples(name=None)]
        tree = data_table(self.browser, headings, data, numeric=(0,),
                          detail=lambda index, _tree: self.explain(source_ids[index]))

        def selected(_event):
            choice = tree.selection()
            if choice:
                self.source_row.set(str(source_ids[int(choice[0])]))

        tree.bind("<<TreeviewSelect>>", selected)
        if len(rows) > PAGE_SIZE:
            pager = tk.Frame(self.browser, bg=WHITE)
            pager.pack(fill="x", pady=(0, 6))
            self.app.action(pager, "Previous", lambda: self._set_page(self.page - 1),
                            enabled=start > 0).pack(side="left")
            self.app.action(pager, "Next", lambda: self._set_page(self.page + 1),
                            enabled=start + len(page) < len(rows)).pack(side="left", padx=6)
            label(pager, f"{start + 1:,}–{start + len(page):,} of {len(rows):,}", color=MUTED).pack(side="left")

    def explain(self, source_row=None):
        run = self.app.run
        if run is None or self.app.stale or self.pending is not None:
            return
        self.explanation = None
        self.error = self.notice = ""
        try:
            source_row = int(self.source_row.get()) if source_row is None else source_row
        except ValueError:
            self.error = "Enter a whole source row number."
        else:
            if source_row not in run.rows.index:
                self.error = f"Source row {source_row:,} was outside this audit’s evaluated rows."
        if self.error:
            self._refresh_evidence()
            return

        try:
            options = self._explanation_options()
        except ValueError as error:
            self.error = str(error)
            self._refresh_evidence()
            return
        self.source_row.set(str(source_row))
        pending = object()
        self.pending = pending
        self._refresh_evidence()

        def finished(explanation, error):
            if self.pending is not pending:
                return
            self.pending = None
            if self.app.run is run and not self.app.stale:
                if error is None:
                    self.explanation = (source_row, explanation)
                else:
                    self.error = str(error)
                self._refresh_evidence()

        self.app.background(lambda: run.explain(source_row, **options), finished)

    def _explanation_options(self):
        if self.background_choice.get() == REFERENCE_GROUP:
            group = self.reference_groups.get(self.reference_group.get())
            if group is None:
                raise ValueError("Choose a reference group in the current breakdown.")
            return {"reference_group": group}
        if self.background_choice.get() == REFERENCE_CASES:
            try:
                rows = tuple(int(value.strip()) for value in self.reference_rows.get().split(","))
            except ValueError as error:
                raise ValueError("Enter one or more reference row numbers separated by commas.") from error
            return {"reference_rows": rows}
        return {}

    def _refresh_evidence(self):
        if self.evidence is not None and self.evidence.winfo_exists():
            state = "disabled" if self.pending is not None else "!disabled"
            for control in (self.explain_button, *self.background_controls):
                control.state([state])
            self._draw_evidence()

    def _draw_evidence(self):
        self.app._clear(self.evidence)
        if self.pending is not None:
            message(self.evidence, "Calculating case explanation…")
        elif self.error:
            message(self.evidence, self.error, "error")
        elif self.explanation is not None:
            source_row, explanation = self.explanation
            _, header = card(self.evidence, f"Source Row {source_row:,}")
            text(header, "The case JSON includes group values and the reference details shown in the evidence.",
                 color=MUTED)
            self.app.action(header, "Save case JSON…", self.save).pack(anchor="w")
            self.save_feedback = text(header, self.notice, color=MUTED, pady=(6, 0))
            self.app.responsive = [group for group in self.app.responsive if group[0].winfo_exists()]
            plain, technical = self.app.pair(self.evidence, "Plain Language", "Technical Evidence")
            text(plain, explanation.text)
            box = tk.Frame(technical, bg=WHITE)
            box.pack(fill="both", expand=True)
            body = tk.Text(box, height=13, width=24, wrap="word", relief="flat", foreground=INK,
                           font="TkFixedFont", takefocus=True)
            scroll = ttk.Scrollbar(box, orient="vertical", command=body.yview)
            body.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right", fill="y")
            body.pack(side="left", fill="both", expand=True)
            body.insert("1.0", technical_text(explanation))
            body.configure(state="disabled")

            def scroll_evidence(event):
                before = body.yview()
                body.yview_scroll(wheel_direction(event), "units")
                if body.yview() != before:
                    return "break"

            body.bind("<MouseWheel>", scroll_evidence)

    def save(self):
        run = self.app.run
        if run is None or self.app.stale or self.explanation is None:
            return
        source_row, explanation = self.explanation
        filename = filedialog.asksaveasfilename(
            parent=self.app, title="Save selected case explanation", defaultextension=".json",
            filetypes=[("JSON files", "*.json")], initialfile=f"{self.app.dataset.path.stem}_row_{source_row}.json",
        )
        if not filename:
            return
        path = Path(filename)
        try:
            run.save_case(path, source_row, explanation)
        except (OSError, ValueError) as error:
            self.notice = f"Could not save this case. {error}"
        else:
            self.notice = f"Saved case to {path.name}."
        self.save_feedback.configure(text=self.notice)
