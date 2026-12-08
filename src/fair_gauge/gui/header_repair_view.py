"""Repair column names using a positional preview of the source CSV."""
from collections import defaultdict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from fair_gauge.gui import engine_adapter as engine
from fair_gauge.gui.widgets import MUTED, WHITE, card, data_table, label, message, text
from fair_gauge.io.loader import HeaderIssue, HeaderRepair


class HeaderRepairView:
    def __init__(self, app, repair: HeaderRepair):
        self.app = app
        self.repair = repair
        self.names = {issue.position: tk.StringVar(app, value=issue.suggestion) for issue in repair.issues}
        self.drops = {issue.position: tk.BooleanVar(app) for issue in repair.issues if issue.identical_to is not None}
        self.error = ""
        self.saving = False

    def build(self, parent):
        source = self.repair.source
        data = self.repair.data
        self.app.heading(parent, "Fix CSV headers", "Give each kept column a distinct name before mapping your data.")
        _, summary = card(parent, source.name)
        text(summary, f"{len(data):,} data rows · {len(data.columns):,} source columns", color=MUTED)
        text(summary, "Compare up to five data rows below. A drop option is available when two copies of a "
             "named column match across every row.", color=MUTED)
        if self.error:
            message(summary, self.error, "error")
        if self.saving:
            message(summary, "Saving and profiling the cleaned CSV…")
        groups: dict[str, list[HeaderIssue]] = defaultdict(list)
        for issue in self.repair.issues:
            groups[issue.name if issue.name.strip() else ""].append(issue)
        for name, issues in groups.items():
            title = f"Duplicate header · {name}" if name else "Blank headers"
            _, panel = card(parent, title)
            positions = [issue.position for issue in issues]
            snippet = data.iloc[:5, [position - 1 for position in positions]]
            rows = ((index, *row) for index, row in enumerate(snippet.itertuples(index=False, name=None), 1))
            data_table(panel, ["Source row", *(f"Column {position}" for position in positions)],
                       rows, numeric=(0,))
            for issue in issues:
                self._field(panel, issue)

    def _field(self, parent, issue):
        field = tk.Frame(parent, bg=WHITE)
        field.pack(fill="x", pady=(0, 6))
        label(field, f"Name for column {issue.position}", size=12, bold=True).pack(side="left", padx=(0, 8))
        entry = ttk.Entry(field, textvariable=self.names[issue.position], width=26)
        entry.pack(side="left", fill="x", expand=True)
        drop = self.drops.get(issue.position)
        if drop is not None:
            def toggle():
                entry.state(["disabled"] if drop.get() else ["!disabled"])

            control = ttk.Checkbutton(field, text=f"Drop copy of column {issue.identical_to}", variable=drop, command=toggle)
            control.pack(side="left", padx=(8, 0))
            if self.saving:
                control.state(["disabled"])
            toggle()
        if self.saving:
            entry.state(["disabled"])

    def save(self):
        if self.saving:
            return
        edits = {position: name.get() for position, name in self.names.items()}
        edits.update({position: None for position, drop in self.drops.items() if drop.get()})
        try:
            cleaned = self.repair.prepare(edits)
        except ValueError as error:
            self.error = str(error)
            self.app.render()
            return

        source = cleaned.source
        filename = filedialog.asksaveasfilename(
            parent=self.app, title="Save cleaned CSV", defaultextension=".csv", filetypes=[("CSV files", "*.csv")],
            initialfile=f"{source.stem}_cleaned.csv", initialdir=source.parent,
        )
        if not filename:
            return
        path = Path(filename)
        self.error = ""
        self.saving = self.app.busy = True
        self.app.render(keep_scroll=True)

        def finished(dataset, error):
            self.saving = self.app.busy = False
            if error is not None:
                self.error = str(error)
                self.app.render()
            else:
                self.app._open_dataset(dataset)

        self.app.background(lambda: engine.save_repaired_dataset(path, cleaned), finished)
