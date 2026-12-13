"""Present baseline and exploratory audit results without changing the run snapshot."""
from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog, ttk

from fair_gauge.gui import engine_adapter as engine
from fair_gauge.gui.case_view import CaseView
from fair_gauge.core.fairness import pairwise_rate_difference
from fair_gauge.gui.widgets import (
    BG, CHART, INK, MUTED, WHITE, card, data_table, dialog, label, message, text,
)
from fair_gauge.reporting.exporter import export_charts, export_json, export_pdf
from fair_gauge.reporting.interpretation import fairness_findings, review_context

TABS = ("Overview", "Groups & Intersections", "Disparities", "Thresholds", "Model Explanation")
METRICS = {
    "selection_rate": "Selection rate", "accuracy": "Accuracy", "precision": "Precision",
    "tpr": "Recall (true-positive rate)", "fpr": "False-positive rate", "fnr": "False-negative rate",
}
RATE_COUNTS = {
    "selection_rate": ("Predicted positives", "Evaluated rows"),
    "accuracy": ("Correct predictions", "Evaluated rows"),
    "precision": ("True positives", "Predicted positives"),
    "tpr": ("True positives", "Observed positives"),
    "fpr": ("False positives", "Observed negatives"),
    "fnr": ("False negatives", "Observed positives"),
}
NO_OUTCOME = ("Observed outcome not selected. Accuracy, precision, recall, false-positive/negative rates, "
              "and outcome-based disparities are unavailable.")
WARNING_CODE = re.compile(r"([A-Z][A-Z0-9_]+:)\s+(.*)", re.DOTALL)
STALE = "Results are out of date. You changed the setup. Revalidate and rerun to refresh results."
EXPORT_FORMATS = {
    "json": (".json", "JSON files", export_json),
    "pdf": (".pdf", "PDF reports", export_pdf),
    "charts": (".zip", "ZIP archives", export_charts),
}


def group_name(values):
    return " · ".join(f"{column} = {value}" for column, value in values.items())


def percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def support(rate):
    return f"{rate.numerator:,} / {rate.denominator:,}"


def rate_and_count(rate):
    return "N/A" if rate is None else f"{percent(rate.value)} ({support(rate)})"


def disparity_value(value, ratio=False):
    if value is None:
        return "N/A"
    return f"{value:.3g}×" if ratio else f"{value * 100:+.1f} pp"


def interval_text(interval, *, difference=False, ratio=False, method=True):
    if interval is None:
        return "Interval not available"
    if ratio:
        bounds = f"{interval.lower:.3g}–{interval.upper:.3g}×"
    elif difference:
        bounds = f"{interval.lower * 100:+.1f} to {interval.upper * 100:+.1f} pp"
    else:
        bounds = f"{interval.lower:.1%}–{interval.upper:.1%}"
    name = interval.method.replace("_", " ").capitalize()
    return f"{interval.level * 100:g}% {name} CI · {bounds}" if method else bounds


def gap_note(estimate):
    """Summarize availability, interval fallback and left-out rates for an overall gap."""
    info = estimate.bootstrap_metadata or {}
    notes = [estimate.undefined_reason or info.get("interval_unavailable_reason")]
    if info.get("exact_fallback_reason"):
        notes.append("Exact interval: the bootstrap could not run")
    excluded = estimate.excluded_rates or []
    if excluded:
        note = f"Leaves out {len(excluded)} low-support rate{'' if len(excluded) == 1 else 's'}"
        everyone = estimate.all_groups
        if everyone is not None:
            note += f" · all groups {disparity_value(everyone.value)}"
            if everyone.interval is not None:
                note += f" ({interval_text(everyone.interval, difference=True, method=False)})"
        notes.append(note)
    return " · ".join(note for note in notes if note) or "—"


def _notice(parent, notice):
    """A warning box with its code, such as SMALL_GROUP:, in bold."""
    match = WARNING_CODE.fullmatch(notice)
    if match is None:
        return message(parent, notice, "warning")
    return message(parent, match.group(2), "warning", lead=match.group(1))


class ResultsView:
    def __init__(self, app):
        self.app = app
        self.cutoff = tk.StringVar(app)
        self.operator = tk.StringVar(app)
        self.cases = CaseView(app)
        self.exporting = False
        self.reset()

    def reset(self):
        self.tab = 0
        self.columns = None
        self.confusion_breakdown = ()
        self.group_metric = "selection_rate"
        self.references = {}
        self.comparisons = {}
        self.threshold = None
        self.exploring = False
        self.threshold_error = ""
        self.export_notice = ""
        self.model_summary = None
        self.model_pending = None
        self.model_error = ""
        self.group_summary = None
        self.group_pending = None
        self.group_error = None
        self.cases.reset()

    @property
    def run(self):
        return self.app.run

    @property
    def groups(self):
        return self.run.breakdowns[self.columns].by_group

    def _indices(self):
        reference = self.references.get(self.columns, 0)
        remaining = [index for index in range(len(self.groups)) if index != reference]
        comparison = self.comparisons.get(self.columns)
        if comparison not in remaining:
            comparison = remaining[0] if remaining else None
        return reference, comparison

    def session_state(self):
        state = {
            "tab": TABS[self.tab],
            "breakdown": list(self.columns or ()),
            "confusion_breakdown": list(self.confusion_breakdown),
            "group_metric": self.group_metric,
            "cutoff": self.cutoff.get(),
            "operator": self.operator.get(),
        }
        for key, selections in (("references", self.references), ("comparisons", self.comparisons)):
            state[key] = [
                {"breakdown": list(columns), "group": self.run.breakdowns[columns].by_group[index].group_values}
                for columns, index in selections.items()
            ]
        if self.threshold is not None:
            state["applied"] = {"cutoff": self.threshold.threshold_results[0].threshold,
                                "operator": self.threshold.metadata["threshold_exploration"]["operator"]}
        return state

    def restore_session_state(self, state):
        breakdowns = self.run.breakdowns

        def saved_breakdown(value):
            if isinstance(value, list) and all(isinstance(column, str) for column in value):
                columns = tuple(value)
                if columns in breakdowns:
                    return columns

        # Case-insensitive so sessions saved before tab names were capitalized reopen on the same tab.
        tab = str(state.get("tab", "")).casefold()
        self.tab = next((index for index, name in enumerate(TABS) if name.casefold() == tab), 0)
        self.columns = saved_breakdown(state.get("breakdown")) or tuple(self.run.config.sensitive_columns)
        self.confusion_breakdown = saved_breakdown(state.get("confusion_breakdown")) or ()
        metric = state.get("group_metric")
        if isinstance(metric, str) and metric in self.run.baseline.overall.rates:
            self.group_metric = metric
        for key, selections in (("references", self.references), ("comparisons", self.comparisons)):
            entries = state.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    columns = saved_breakdown(entry.get("breakdown"))
                    if columns is not None:
                        for index, group in enumerate(breakdowns[columns].by_group):
                            if entry.get("group") == group.group_values:
                                selections[columns] = index
                                break

        cutoff, operator = state.get("cutoff"), state.get("operator")
        self.cutoff.set(cutoff if isinstance(cutoff, str) else "")
        self.operator.set(operator if operator in (">=", ">", "<=", "<") else ">=")
        applied = state.get("applied")
        if isinstance(applied, dict) and not self.run.scores.empty:
            cutoff, operator = applied.get("cutoff"), applied.get("operator")
            if type(cutoff) in (int, float) and operator in (">=", ">", "<=", "<"):
                return cutoff, operator

    def build(self, parent):
        config = self.run.config
        if self.columns is None:
            # Multiple sensitive attributes default to their full combination, not the first attribute alone.
            self.columns = tuple(config.sensitive_columns)
            scores = self.run.scores
            initial = config.score_cutoff
            if initial is None and not scores.empty:
                initial = float(scores.quantile(0.5, interpolation="nearest"))
            self.cutoff.set("" if initial is None else str(initial))
            self.operator.set(config.score_operator or ">=")

        self.app.heading(parent, "Audit Results",
                         "Compare group rates, explain the model or individual predictions, or export the audit.")
        if self.app.stale:
            message(parent, STALE, "warning")
        _, banner = card(parent, self.app.dataset.path.name)
        baseline = self.run.baseline
        rule = baseline.metadata["score_rule"]
        source = baseline.metadata["prediction_source"]
        if source in ("trained_model", "imported_model"):
            origin = "Trained" if source == "trained_model" else "Imported"
            algorithm = baseline.metadata["model_provenance"]["algorithm"]
            provenance = f"Baseline · {origin} {algorithm}"
            if rule is None:
                provenance += " · Classifier labels"
        elif rule is None:
            provenance = f"Baseline · Supplied labels from {config.prediction_column!r}"
        else:
            provenance = "Baseline"
        if rule is not None:
            score = "Positive-class probability" if self.run.audit.model is not None else rule["column"]
            provenance += f" · {score} {rule['operator']} {rule['cutoff']:g} · Positive label {config.positive_label!r}"
        text(banner, provenance, color=MUTED)
        split = baseline.metadata.get("training_split")
        if split is not None:
            text(banner, f"{split['training_rows']:,} training rows · "
                 f"{split['held_out_rows']:,} held-out rows in the audit", color=MUTED)
        text(banner, f"{baseline.overall.row_count:,} analyzed · {len(baseline.metadata['excluded_rows']):,} excluded"
             f" · {config.confidence_level * 100:g}% confidence · "
             f"{'Observed outcomes mapped' if config.target_column else 'Predictions only'}", color=MUTED, pady=0)

        if self.export_notice:
            message(parent, self.export_notice, "success")
        tabs = tk.Frame(parent, bg=BG)
        tabs.pack(fill="x", pady=(0, self.app.px(12)))
        self.tab_buttons = []
        for index, title in enumerate(TABS):
            button = ttk.Button(tabs, text=title, style="Selected.Tab.TButton" if index == self.tab else "Tab.TButton",
                                command=lambda index=index: self._switch_tab(index))
            button.pack(side="left", padx=(0, self.app.px(4)))
            self.tab_buttons.append(button)
        ttk.Separator(tabs, orient="horizontal").pack(side="bottom", fill="x")
        for index, button in enumerate(self.tab_buttons):
            button.bind("<Left>", lambda _e, i=index: self._switch_tab((i - 1) % len(TABS)))
            button.bind("<Right>", lambda _e, i=index: self._switch_tab((i + 1) % len(TABS)))

        self.content = tk.Frame(parent, bg=BG)
        self.content.pack(fill="x")
        self._render_tab()

    def _switch_tab(self, index):
        self.tab = index
        for index, button in enumerate(self.tab_buttons):
            button.configure(style="Selected.Tab.TButton" if index == self.tab else "Tab.TButton")
        self._render_tab()
        self.tab_buttons[self.tab].focus_set()

    def _render_tab(self):
        self.app._close_detail()
        self.app._clear(self.content)
        self.app.responsive = [group for group in self.app.responsive if group[0].winfo_exists()]
        (self._overview, self._groups, self._disparities, self._thresholds, self._model_explanation)[self.tab](self.content)

    def _model_explanation(self, parent):
        if self.app.stale:
            return
        if self.run.audit.model is None:
            _, panel = card(parent, "Model Explanation")
            text(panel, self.run.audit.explain_model().text)
            return
        summary = self.model_summary
        if self.model_pending is not None:
            message(parent, "Calculating feature effects across audit cases…")
        elif summary is None:
            _, panel = card(parent, "Model Explanation")
            if self.model_error:
                message(panel, self.model_error, "error")
            self.app.action(panel, "Explain model", self._explain_model, primary=True,
                            enabled=self.group_pending is None).pack(anchor="w")
        else:
            _, plain = card(parent, "Plain Language")
            text(plain, summary.text)
            if summary.ranked_features:
                _, technical = card(parent, "Technical Evidence")
                background = self.run.baseline.metadata["explanation_background"]
                text(technical, f"{summary.explained_rows:,} verified of {summary.selected_rows:,} selected "
                     f"and {summary.audited_rows:,} audited. Shared background: {background['rows']:,} rows "
                     f"from {'training' if background['source'] == 'training_background' else 'the audit'}.",
                     color=MUTED)
                probability = summary.units == "probability"
                scale = 100 if probability else 1
                units = "percentage points" if probability else "log-odds"
                rows = [(rank, item.feature, f"{item.mean_absolute_effect * scale:.4g}")
                        for rank, item in enumerate(summary.ranked_features, 1)]
                data_table(technical, ("Rank", "Feature", f"Mean absolute effect ({units})"), rows, numeric=(0, 2))
        self._group_explanation(parent)

    def _group_explanation(self, parent):
        _, panel = card(parent, "Compare Feature Effects Between Groups")
        self._breakdown_picker(panel)
        reference, comparison = self._indices()
        if comparison is None:
            message(panel, "A feature comparison needs two groups in the selected breakdown.")
            return
        names = [group_name(group.group_values) for group in self.groups]
        candidates = [i for i in range(len(names)) if i != reference]
        self._choose(panel, "Reference Group", names, reference, self._set_reference, key="reference")
        self._choose(panel, "Comparison Group", [names[i] for i in candidates], candidates.index(comparison),
                     lambda i: self._set_comparison(candidates[i]), key="comparison")
        text(panel, "Compare signed average effects using the same background. This describes the model's "
             "scores, not a gap in decision rates or evidence of causation.", color=MUTED)
        key = (self.columns, comparison, reference)
        if self.group_pending is not None:
            message(panel, "Calculating feature effects for the selected pair…")
        elif self.group_summary is not None and self.group_summary[0] == key:
            summary = self.group_summary[1]
            for name, counts in ((names[comparison], summary.comparison_counts), (names[reference], summary.reference_counts)):
                audited, selected, verified = counts
                text(panel, f"{name}: {verified:,} verified of {selected:,} selected ({audited:,} audited).", color=MUTED)
            for warning in summary.warnings:
                message(panel, warning, "warning")
            if summary.score_difference is None:
                message(panel, "Both groups need verified feature effects to compare model scores.")
                return
            text(panel, f"Mean score difference (comparison minus reference): {disparity_value(summary.score_difference)}.")
            data_table(panel, ("Feature", "Comparison mean", "Reference mean", "Difference"),
                       [(row.feature, disparity_value(row.comparison_mean), disparity_value(row.reference_mean),
                         disparity_value(row.difference)) for row in summary.ranked_features], numeric=(1, 2, 3))
        else:
            if self.group_error is not None and self.group_error[0] == key:
                message(panel, self.group_error[1], "error")
            self.app.action(panel, "Compare group effects", lambda: self._compare_group_effects(key),
                            enabled=self.model_pending is None).pack(anchor="w")

    def _compare_group_effects(self, key):
        run = self.run
        if run is None or self.app.stale or self.group_pending is not None or self.model_pending is not None:
            return
        columns, comparison, reference = key
        groups = run.breakdowns[columns].by_group
        pending = object()
        self.group_pending = pending
        self.group_error = None
        self._render_tab()

        def finished(summary, error):
            if self.group_pending is not pending:
                return
            self.group_pending = None
            if self.run is not run or self.app.stale:
                return
            if error is None:
                self.group_summary = (key, summary)
            else:
                self.group_error = (key, str(error))
            if self.app.step == 3 and TABS[self.tab] == "Model Explanation" and self.content.winfo_exists():
                self._render_tab()

        self.app.background(lambda: run.audit.explain_group_difference(
            groups[comparison].group_values, groups[reference].group_values,
        ), finished)

    def _explain_model(self):
        run = self.run
        if run is None or self.app.stale or self.model_pending is not None or self.group_pending is not None:
            return
        pending = object()
        self.model_pending = pending
        self.model_error = ""
        self._render_tab()

        def finished(summary, error):
            if self.model_pending is not pending:
                return
            self.model_pending = None
            if self.run is not run or self.app.stale:
                return
            self.model_summary = summary
            self.model_error = "" if error is None else str(error)
            if self.app.step == 3 and TABS[self.tab] == "Model Explanation" and self.content.winfo_exists():
                self._render_tab()

        self.app.background(run.audit.explain_model, finished)

    def _choose(self, parent, title, choices, current, change, *, width=28, key=None, enabled=True, default=0):
        frame = tk.Frame(parent, bg=WHITE)
        frame.pack(fill="x", pady=(self.app.px(1), self.app.px(7)))
        label(frame, title, size=12, bold=True, width=116).pack(side="left", padx=(0, self.app.px(10)))
        # Native controls give long values keyboard scrolling and retain the full strings.
        display = [name if len(name) < 64 else f"{index + 1}. {name[:58]}…"
                   for index, name in enumerate(choices)]
        if len(set(display)) != len(display):
            display = [f"{index + 1}. {name}" for index, name in enumerate(choices)]
        widget = ttk.Combobox(frame, values=display, state="readonly" if enabled else "disabled", width=width)
        widget.current(current)
        widget.pack(side="left", fill="x", expand=True)
        if key:
            self.selectors[key] = widget
        widget.bind("<<ComboboxSelected>>", lambda _e: change(widget.current()))

        def clear():
            widget.focus_set()
            if widget.current() != default:
                widget.current(default)
                change(default)

        self.app.action(frame, "Clear", clear, enabled=enabled).pack(side="left", padx=(self.app.px(6), 0))
        return widget

    def _breakdown_picker(self, parent):
        self.selectors = {}
        choices = list(self.run.breakdowns)
        if len(choices) <= 1:
            text(parent, " · ".join(self.columns), color=MUTED)
            return

        def changed(index):
            self.columns = choices[index]
            self.threshold = None
            self.threshold_error = ""
            self._rerender("breakdown")

        self._choose(parent, "Group By", [" · ".join(columns) for columns in choices], choices.index(self.columns),
                     changed, key="breakdown", enabled=not self.exploring,
                     default=choices.index(tuple(self.run.config.sensitive_columns)))

    def _rerender(self, key=None):
        self._render_tab()
        if key and key in self.selectors:
            self.selectors[key].focus_set()

    def _metric_picker(self, parent, rates):
        keys = tuple(rates)
        if len(keys) > 1:
            def changed(index):
                self.group_metric = keys[index]
                self._rerender("group_metric")

            self._choose(parent, "Metric", [METRICS[key] for key in keys],
                         keys.index(self.group_metric), changed, key="group_metric")

    def _overview(self, parent):
        result = self.run.baseline
        records = result.metadata["excluded_rows"]
        notices = list(dict.fromkeys(
            warning for summary in self.run.breakdowns.values() for warning in summary.warnings
        ))
        retained = result.overall.row_count
        stats = tk.Frame(parent, bg=BG)
        stats.pack(fill="x", pady=(0, self.app.px(12)))
        for index, (name, value, detail) in enumerate([
            ("Retained rows", f"{retained:,}", f"of {result.metadata['input_rows']:,} source rows"),
            ("Excluded rows", f"{len(records):,}", "Recorded in the audit report"),
            ("Confidence level", f"{self.run.config.confidence_level * 100:g}%", "Wilson intervals for proportions"),
            ("Reliability notices", f"{len(notices):,}", "Across selected attributes"),
        ]):
            stats.columnconfigure(index, weight=1, uniform="stats")
            tile, content = card(stats, pack=False)
            tile.grid(row=0, column=index, sticky="nsew", padx=(0, 8) if index < 3 else 0)
            text(content, name, size=11, color=MUTED, pady=(0, 3))
            text(content, value, size=23, bold=True, pady=(0, 3))
            text(content, detail, size=11, color=MUTED, pady=0)

        chart, overall = self.app.pair(parent, "Selection Rate by Group", "Overall Metrics")
        text(chart, f"Share of retained rows predicted {self.run.config.positive_label!r}.", color=MUTED)
        self._chart(chart, self.groups)
        self.app.action(chart, "View groups", lambda: self._switch_tab(1)).pack(anchor="w", pady=(5, 0))
        rates = result.overall.rates
        grid = tk.Frame(overall, bg=WHITE)
        grid.pack(fill="x")
        for index, (key, rate) in enumerate(rates.items()):
            tile, content = card(grid, pack=False)
            column = index % 2
            grid.columnconfigure(column, weight=1, uniform="metrics")
            tile.grid(row=index // 2, column=column, sticky="nsew", padx=(0, 6), pady=3)
            text(content, METRICS[key], size=11, bold=True, color=MUTED, pady=(0, 3))
            text(content, percent(rate.value), size=18, bold=True, pady=(0, 3))
            numerator, denominator = RATE_COUNTS[key]
            text(content, f"{support(rate)}\n{numerator} / {denominator.lower()}", size=11, color=MUTED, pady=0)
            if rate.undefined_reason:
                text(content, rate.undefined_reason, size=11, color=MUTED)
        self.app.action(overall, "Metric details", lambda: self._metric_detail(result.overall, self.app.focus_get())).pack(
            anchor="w", pady=(8, 0))

        self._confusion_panel(parent)
        _, reliability = card(parent, "Warnings: Reliability and Data Notices")
        all_notices = list(dict.fromkeys([*result.warnings, *notices]))
        if all_notices:
            self._notices(reliability, all_notices)
        else:
            text(reliability, "No reliability notices for this run.", color=MUTED)

    def _notices(self, parent, notices, visible=7):
        """Show each notice wrapped in full; past the first few, scroll inside a fixed-height list."""
        if len(notices) <= visible:
            for notice in notices:
                _notice(parent, notice)
            return
        box = tk.Frame(parent, bg=WHITE)
        box.pack(fill="x")
        box.columnconfigure(0, weight=1)
        canvas = tk.Canvas(box, bg=WHITE, highlightthickness=0, height=1, yscrollincrement=self.app.px(18))
        canvas.grid(row=0, column=0, sticky="ew")
        bar = ttk.Scrollbar(box, orient="vertical", command=canvas.yview)
        bar.grid(row=0, column=1, sticky="ns", padx=(self.app.px(6), 0))
        canvas.configure(yscrollcommand=bar.set)
        inner = tk.Frame(canvas, bg=WHITE)
        window = canvas.create_window(0, 0, anchor="nw", window=inner)
        boxes = [_notice(inner, notice) for notice in notices]

        pending = False

        def fit():
            nonlocal pending
            pending = False
            if not canvas.winfo_exists():
                return
            # The viewport ends where the next notice begins, so exactly `visible` notices show at once.
            canvas.configure(height=max(1, boxes[visible].winfo_y()),
                             scrollregion=(0, 0, inner.winfo_width(), inner.winfo_height()))

        def refit(_event=None):
            # Wrapping settles after several layout passes; measure once they have finished.
            nonlocal pending
            if not pending:
                pending = True
                canvas.after_idle(fit)

        def scroll(direction):
            before = canvas.yview()
            canvas.yview_scroll(direction, "units")
            return canvas.yview() != before

        for widget in (inner, *boxes):
            widget.bind("<Configure>", refit, add="+")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        box.scroll_vertical = scroll

    def _confusion_panel(self, parent):
        overall = self.run.baseline.overall
        if overall.confusion_counts is None:
            message(parent, NO_OUTCOME)
            return

        _, panel = card(parent, "Confusion Counts")
        breakdowns = self.run.breakdowns
        choices = [(), *breakdowns]
        all_rows = "All analyzed rows"
        table = tk.Frame(panel, bg=WHITE)

        def show_counts(index):
            breakdown = choices[index]
            self.confusion_breakdown = breakdown
            self.app._clear(table)
            groups = breakdowns[breakdown].by_group if breakdown else [overall]
            rows = []
            for group in groups:
                counts = group.confusion_counts
                rows.append((group_name(group.group_values) if group.group_values else all_rows,
                             f"{group.row_count:,}", f"{counts.true_positives:,}", f"{counts.false_positives:,}",
                             f"{counts.true_negatives:,}", f"{counts.false_negatives:,}"))
            data_table(table, ("Group", "Rows (N)", "True positives", "False positives", "True negatives",
                               "False negatives"), rows, numeric=(1, 2, 3, 4, 5))

        current = choices.index(self.confusion_breakdown)
        self._choose(panel, "Group By", [all_rows, *(" · ".join(columns) for columns in breakdowns)],
                     current, show_counts)
        table.pack(fill="x")
        show_counts(current)

    def _chart(self, parent, groups):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import PercentFormatter

        count = len(groups)
        visible_rows = min(count, 8)
        frame = tk.Frame(parent, bg=WHITE)
        frame.pack(fill="x")
        frame.columnconfigure(0, weight=1)
        figure = Figure(figsize=(5, 0.97 + 0.30 * visible_rows), dpi=100 * self.app.ui_scale, facecolor=WHITE)
        axes = figure.add_axes((0.10, 0.23, 0.80, 0.72))
        plot = FigureCanvasTkAgg(figure, master=frame)
        canvas = plot.get_tk_widget()
        # The figure already uses the same monitor scale as the surrounding UI.
        canvas.unbind("<Map>")

        def dispose(_event):
            # Dispose of Tk resources on the GUI thread before the figure becomes
            # eligible for cyclic garbage collection during an audit worker's run.
            if plot._idle_draw_id is not None:
                canvas.after_cancel(plot._idle_draw_id)
                plot._idle_draw_id = None
            plot._tkphoto = None
            figure.set_canvas(None)

        canvas.bind("<Destroy>", dispose, add="+")
        canvas.configure(highlightthickness=0, takefocus=0)
        canvas.grid(row=0, column=0, sticky="ew")
        legend = tk.Frame(frame, bg=WHITE)
        legend.grid(row=1, column=0, sticky="ew")
        first = 0
        bar = None

        def draw():
            stop = first + visible_rows
            visible = groups[first:stop]
            values = [group.rates["selection_rate"].value for group in visible]
            axes.clear()
            axes.barh(range(visible_rows), values, color=CHART, height=0.55)
            for index, value in enumerate(values):
                axes.text(min(value + 0.025, 0.96), index, percent(value), va="center",
                          ha="right" if value > 0.86 else "left", fontsize=8,
                          color=WHITE if value > 0.86 else INK)
            axes.set(yticks=list(range(visible_rows)),
                     yticklabels=[str(i) for i in range(first + 1, stop + 1)],
                     xlim=(0, 1), xticks=(0, .25, .5, .75, 1))
            axes.invert_yaxis()
            axes.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axes.tick_params(axis="both", length=0, labelsize=8, colors=MUTED)
            axes.spines[:].set_visible(False)
            axes.grid(axis="x", color="#E9EDF1")
            axes.set_axisbelow(True)
            plot.draw_idle()
            self.app._clear(legend)
            for i, group in enumerate(visible, first + 1):
                rate = group.rates["selection_rate"]
                text(legend, f"{i}. {group_name(group.group_values)}  ·  {percent(rate.value)}",
                     size=11, color=MUTED, pady=(0, 2))
            if bar is not None:
                bar.set(first / count, stop / count)

        def move(position):
            nonlocal first
            position = min(max(position, 0), count - visible_rows)
            if position == first:
                return False
            first = position
            draw()
            return True

        if count > visible_rows:
            def scroll(action, value, unit=None):
                if action == "moveto":
                    move(round(float(value) * count))
                else:
                    move(first + int(value) * (visible_rows if unit == "pages" else 1))

            bar = ttk.Scrollbar(frame, orient="vertical", command=scroll)
            bar.grid(row=0, column=1, rowspan=2, sticky="ns")
            frame.scroll_vertical = lambda direction: move(first + direction)
        draw()


    def _reliability(self, group):
        config = self.run.config
        flags = []
        if group.row_count < config.min_group_size:
            flags.append("Low N")
        if any(rate.denominator < config.min_metric_denominator for rate in group.rates.values()):
            flags.append("Low metric support (left out of gaps)" if config.exclude_low_support
                         else "Low metric support")
        if any(rate.value is None for rate in group.rates.values()):
            flags.append("Undefined metric")
        return " · ".join(flags) or "—"

    def _metric_detail(self, group, invoker):
        config = self.run.config
        details = [("Rows analyzed", f"{group.row_count:,}")]
        if group.group_values and group.row_count < config.min_group_size:
            details.append(("Low group support",
                            f"{group.row_count:,} rows is below the {config.min_group_size:,}-row warning threshold."))
        for key, rate in group.rates.items():
            numerator, denominator = RATE_COUNTS[key]
            value = (f"{rate_and_count(rate)} · {numerator} / {denominator.lower()}\n"
                     f"{interval_text(rate.interval)}")
            if rate.undefined_reason:
                cause = {
                    "No actual positives.": "No observed positive outcomes in this group.",
                    "No actual negatives.": "No observed negative outcomes in this group.",
                }.get(rate.undefined_reason, rate.undefined_reason)
                value += f"\n{cause} The denominator is {rate.denominator:,}."
            if rate.denominator < config.min_metric_denominator:
                value += f"\nLow metric support · below the {config.min_metric_denominator:,}-row warning threshold."
                if config.exclude_low_support:
                    value += " Left out of the overall gaps."
            details.append((METRICS[key], value))
        if group.confusion_counts:
            counts = group.confusion_counts
            details.append(("Confusion counts",
                            f"TP {counts.true_positives:,} · FP {counts.false_positives:,} · "
                            f"TN {counts.true_negatives:,} · FN {counts.false_negatives:,}"))
        title = group_name(group.group_values) if group.group_values else "Overall Metric Details"
        self.app.show_detail(invoker, title, details)

    def _groups(self, parent):
        _, controls = card(parent, "Group Breakdown")
        self._breakdown_picker(controls)
        groups = self.groups
        reference, _ = self._indices()
        self._choose(controls, "Reference Group", [group_name(group.group_values) for group in groups],
                     reference, self._set_reference, key="reference")
        self._metric_picker(controls, groups[0].rates)
        text(controls, "Difference = comparison group − reference group, in percentage points.", color=MUTED)
        intersections = [columns for columns in self.run.breakdowns if len(columns) > 1]
        if intersections and len(self.columns) == 1:
            self.app.action(controls, "View intersections",
                            lambda: self._set_breakdown(intersections[-1]), enabled=not self.exploring).pack(anchor="w")
        level = self.run.config.confidence_level
        title = "Intersection Results" if len(self.columns) > 1 else f"Group Results · {self.columns[0]}"
        _, table = card(parent, title)
        metric = self.group_metric
        headings = [
            "Intersection group" if len(self.columns) > 1 else "Group", "Rows (N)", *RATE_COUNTS[metric],
            METRICS[metric], f"{level * 100:g}% Wilson CI", "Difference vs reference", "Reliability",
        ]
        rows = []
        for index, group in enumerate(groups):
            rate = group.rates[metric]
            gap = ("Reference" if index == reference else disparity_value(
                pairwise_rate_difference(group, groups[reference], metric).value))
            rows.append((group_name(group.group_values), f"{group.row_count:,}",
                         f"{rate.numerator:,}", f"{rate.denominator:,}", percent(rate.value),
                         interval_text(rate.interval, method=False), gap, self._reliability(group)))
        text(table, "Select a row and press Enter to inspect support and uncertainty.", color=MUTED)
        data_table(table, headings, rows, numeric=tuple(range(1, len(headings) - 1)),
                   detail=lambda index, tree: self._metric_detail(groups[index], tree))
        self.cases.build(parent, self.columns, groups)

    def _set_breakdown(self, columns):
        self.columns = columns
        self.threshold = None
        self.threshold_error = ""
        self._rerender("breakdown")

    def _set_reference(self, index):
        self.references[self.columns] = index
        self._rerender("reference")

    def _set_comparison(self, index):
        self.comparisons[self.columns] = index
        self._rerender("comparison")

    def _disparities(self, parent):
        _, controls = card(parent, "Compare Groups")
        self._breakdown_picker(controls)
        text(controls, "Difference = comparison group − reference group, in percentage points. "
             "Disparate impact divides the comparison selection rate by the reference rate.", color=MUTED)
        groups = self.groups
        names = [group_name(group.group_values) for group in groups]
        reference, comparison = self._indices()
        self._choose(controls, "Reference Group", names, reference, self._set_reference, key="reference")
        if comparison is not None:
            candidates = [index for index in range(len(groups)) if index != reference]
            self._choose(controls, "Comparison Group", [names[index] for index in candidates], candidates.index(comparison),
                         lambda index: self._set_comparison(candidates[index]), key="comparison")
            self._pairwise_table(parent, groups[comparison], groups[reference])
        else:
            message(controls, "A comparison needs two groups in the selected breakdown.")

        _, aggregate = card(parent, "Gaps Across All Groups in This Breakdown")
        text(aggregate, "The highest rate minus the lowest rate. Equalized odds uses the larger of the "
             "true-positive and false-positive rate gaps.", color=MUTED)
        breakdown = self.run.breakdowns[self.columns]
        estimates = breakdown.disparities
        findings = fairness_findings(breakdown)
        if findings:
            details = [("Reading this summary", review_context(breakdown))]
            details.extend((f"{finding.title} · {finding.status}", finding.text) for finding in findings)
            self.app.action(
                aggregate, "Explain fairness metrics", lambda: dialog(aggregate, "What the audit found", details),
            ).pack(anchor="w", pady=(2, 8))
        data_table(aggregate, ("Metric", "Gap", "Confidence interval", "Note"),
                   [(estimate.metric.replace("_", " ").capitalize(), disparity_value(estimate.value),
                     interval_text(estimate.interval, difference=True), gap_note(estimate))
                    for estimate in estimates], numeric=(1,))
        self._left_out_rates(parent, estimates)
        self._equalized_odds_counts(parent, estimates)
        if self.run.config.target_column is None:
            message(parent, NO_OUTCOME)

    def _left_out_rates(self, parent, estimates):
        rows = [
            (estimate.metric.replace("_", " ").capitalize(), group_name(item.group_values), METRICS[item.rate],
             f"{item.denominator:,}")
            for estimate in estimates for item in estimate.excluded_rates or ()
        ]
        if not rows:
            return
        _, table = card(parent, "Rates Left Out of the Gaps")
        text(table, f"These rates have fewer than {self.run.config.min_metric_denominator:,} cases, so a "
             "single case can swing them by many points. Each gap above leaves them out, and its note gives "
             "the gap over every group.", color=MUTED)
        data_table(table, ("Gap", "Group", "Rate", "Cases"), rows, numeric=(3,))

    def _equalized_odds_counts(self, parent, estimates):
        evidence = next((estimate.component_rates for estimate in estimates
                         if estimate.metric == "equalized_odds_difference"), None)
        if not evidence:
            return
        _, table = card(parent, "Equalized Odds Counts by Group")
        rows = [
            (group_name(group.group_values), rate_and_count(group.rates.get("tpr")), rate_and_count(group.rates.get("fpr")))
            for group in evidence
        ]
        data_table(table, ("Group", "Recall (TP / observed positives)", "FPR (FP / observed negatives)"),
                   rows, numeric=(1, 2))

    def _pairwise_table(self, parent, comparison, reference, *, title="Pairwise Disparities"):
        _, table = card(parent, title)
        text(table, f"{group_name(comparison.group_values)} vs {group_name(reference.group_values)}", bold=True)
        text(table, "The selection-rate ratio is disparate impact. Select a row and press Enter to see "
             "the count definitions, confidence methods, and any availability notes.", color=MUTED)
        estimates = self.run.compare_groups(comparison, reference)
        level = self.run.config.confidence_level
        rows = []
        details = []
        for key, a in comparison.rates.items():
            difference = estimates[key]
            ratio = estimates["ratio" if key == "selection_rate" else f"{key}_ratio"]
            b = reference.rates[key]
            name = METRICS[key]
            gap = disparity_value(difference.value)
            multiple = disparity_value(ratio.value, ratio=True)
            rows.append((name, rate_and_count(a), rate_and_count(b), gap, multiple,
                         interval_text(difference.interval, difference=True, method=False),
                         interval_text(ratio.interval, ratio=True, method=False)))
            numerator, denominator = RATE_COUNTS[key]
            info = [
                ("Counts", f"{numerator} / {denominator.lower()}"),
                ("Comparison group", f"{group_name(comparison.group_values)} · {rate_and_count(a)}"),
                ("Reference group", f"{group_name(reference.group_values)} · {rate_and_count(b)}"),
                ("Difference", f"{gap} · {interval_text(difference.interval, difference=True)}"),
                ("Ratio", f"{multiple} · {interval_text(ratio.interval, ratio=True)}"),
            ]
            if difference.undefined_reason:
                info.append(("Difference availability", difference.undefined_reason))
            ratio_reason = ratio.undefined_reason or (ratio.bootstrap_metadata or {}).get("interval_unavailable_reason")
            if ratio_reason:
                info.append(("Ratio availability", ratio_reason))
            if self._reliability(comparison) != "—" or self._reliability(reference) != "—":
                info.append(("Reliability", f"Comparison · {self._reliability(comparison)}\n"
                             f"Reference · {self._reliability(reference)}"))
            details.append((name, info))
        data_table(table, ("Metric", "Comparison rate (count)", "Reference rate (count)", "Difference", "Ratio",
                           f"{level * 100:g}% Difference CI", f"{level * 100:g}% Ratio CI"),
                   rows, numeric=(1, 2, 3, 4, 5, 6), detail=lambda i, tree: self.app.show_detail(tree, *details[i]))

    def _score_scale(self):
        return "Probability (0–1)" if self.run.config.score_scale == "probability" else "General numeric score"

    def _thresholds(self, parent):
        _, controls = card(parent, "Exploratory Cutoff")
        scores = self.run.scores
        if scores.empty:
            reason = ("The mapped score column has no usable scores." if self.run.config.score_column else
                      "No score column selected. Threshold exploration needs a numeric score.")
            text(controls, reason + " Supplied labels remain the baseline.", color=MUTED)
            return
        baseline_count = self.run.baseline.overall.row_count
        score_name = "Model score" if self.run.audit.model is not None else self.run.config.score_column
        text(controls, f"{score_name} · {self._score_scale()} · "
             f"Observed range {scores.min():g}–{scores.max():g}", bold=True)
        text(controls, f"Baseline population {baseline_count:,}  ·  Usable-score population {len(scores):,}", bold=True)
        text(controls, "Exploration only. The original audit uses the baseline rule shown above.", color=MUTED)
        if len(scores) != baseline_count:
            message(controls, "The populations differ. Comparisons may reflect both the cutoff and missing scores.", "warning")
        self._breakdown_picker(controls)

        controls_row = tk.Frame(controls, bg=WHITE)
        controls_row.pack(fill="x", pady=(3, 6))
        label(controls_row, "Comparison Operator", size=12, bold=True).pack(side="left", padx=(0, 7))
        operator = ttk.Combobox(controls_row, textvariable=self.operator, values=(">=", ">", "<=", "<"),
                                width=4, state="readonly")
        operator.pack(side="left")

        def clear_operator():
            self.operator.set(self.run.config.score_operator or ">=")
            operator.focus_set()

        self.app.action(controls_row, "Clear", clear_operator, enabled=not self.exploring and not self.app.stale).pack(
            side="left", padx=(self.app.px(6), self.app.px(15)))
        label(controls_row, "Cutoff", size=12, bold=True).pack(side="left", padx=(0, 7))
        cutoff = ttk.Entry(controls_row, textvariable=self.cutoff, width=13)
        cutoff.pack(side="left", padx=(0, 8))
        self.threshold_button = self.app.action(controls_row, "Apply cutoff", self.apply_cutoff,
                                                primary=True, enabled=not self.exploring and not self.app.stale)
        self.threshold_button.pack(side="left")
        self.threshold_entry = cutoff
        cutoff.bind("<Return>", lambda _e: self.apply_cutoff())
        if self.exploring or self.app.stale:
            operator.state(["disabled"])
            cutoff.state(["disabled"])
        if self.exploring:
            message(controls, "Calculating exploratory group comparisons…")
        if self.threshold_error:
            message(controls, self.threshold_error, "error")
        if self.threshold is None:
            return
        alternative = self.threshold.threshold_results[0]
        operator_used = self.threshold.metadata["threshold_exploration"]["operator"]
        _, chart = card(parent, f"Exploratory Selection Rates · {operator_used} {alternative.threshold:g}")
        self._chart(chart, alternative.by_group)
        overall = alternative.overall
        _, metrics = card(parent, "Overall Metrics at This Cutoff")
        data_table(metrics, ("Metric", "Rate", "Numerator / denominator", "Confidence interval", "Note"),
                   [(METRICS[key], percent(rate.value), support(rate), interval_text(rate.interval),
                     rate.undefined_reason or "—") for key, rate in overall.rates.items()], numeric=(1, 2))
        _, table = card(parent, "Baseline and Exploratory Rates by Group")
        self._metric_picker(table, overall.rates)
        metric = self.group_metric
        points = {tuple(group.group_values.items()): group for group in alternative.by_group}
        rows = []
        group_details = []
        for baseline in self.groups:
            valid = points.get(tuple(baseline.group_values.items()))
            rows.append((group_name(baseline.group_values), f"{baseline.row_count:,}",
                         rate_and_count(baseline.rates[metric]), f"{valid.row_count:,}" if valid else "0",
                         rate_and_count(valid.rates[metric]) if valid else "No usable scores",
                         self._reliability(valid) if valid else "—"))
            group_details.append(valid)
        def detail(index, tree):
            if group_details[index] is None:
                self.app.show_detail(tree, rows[index][0], [(METRICS[metric], "N/A · No usable scores in this group.")])
            else:
                self._metric_detail(group_details[index], tree)
        numerator, denominator = RATE_COUNTS[metric]
        text(table, f"{METRICS[metric]} · {numerator} / {denominator.lower()}", color=MUTED)
        data_table(table, ("Group", "Baseline N", "Baseline rate (count)", "Exploratory N",
                           "Exploratory rate (count)", "Reliability"), rows, numeric=(1, 2, 3, 4), detail=detail)
        reference, comparison = self._indices()
        if comparison is not None:
            scored_pair = engine.cutoff_group_pair(alternative, self.groups[comparison], self.groups[reference])
            if scored_pair is not None:
                self._pairwise_table(parent, *scored_pair, title="Pairwise Disparities at This Cutoff")
            else:
                message(parent, "Pairwise comparisons need usable scores in both selected groups.")
        self._equalized_odds_counts(parent, alternative.disparities)

    def apply_cutoff(self):
        if self.exploring or self.app.stale:
            return
        try:
            cutoff = float(self.cutoff.get())
        except ValueError:
            self.threshold_error = "Enter a numeric cutoff on the displayed score scale."
            self._render_tab()
            self.threshold_entry.focus_set()
            return
        self.explore(cutoff, self.operator.get())

    def explore(self, cutoff, operator):
        run, columns = self.run, self.columns
        self.exploring = True
        self.threshold_error = ""
        if self.app.step == 3 and self.tab == 3:
            self._render_tab()

        def finished(result, error):
            if self.run is not run:
                return
            self.exploring = False
            if columns == self.columns:
                if error is None:
                    self.threshold = result
                else:
                    self.threshold_error = str(error)
            if self.app.step == 3 and self.tab == 3:
                self._render_tab()
                self.threshold_button.focus_set()

        self.app.background(lambda: engine.explore_cutoff(run, columns, cutoff, operator), finished)

    def export(self, format_name="json"):
        run = self.run
        if self.app.stale or run is None or self.exporting:
            return
        extension, label, writer = EXPORT_FORMATS[format_name]
        filename = filedialog.asksaveasfilename(parent=self.app, title="Export audit report", defaultextension=extension,
                                                filetypes=[(label, f"*{extension}")],
                                                initialfile=f"{self.app.dataset.path.stem}_audit{extension}")
        if not filename:
            return
        path = Path(filename)
        reference, comparison = self._indices()
        groups = self.groups
        columns, threshold = self.columns, self.threshold
        self.exporting = True
        self.app._footer()

        def finished(_result, error):
            self.exporting = False
            if error is None:
                if self.run is run and not self.app.stale:
                    self.export_notice = f"Saved audit report to {path.name}"
                if self.app.step == 3:
                    self.app.render(keep_scroll=True)
            else:
                self.app._footer()
                dialog(self.app.focus_get() or self.app, "The report could not be saved", [
                    ("Choose another location and retry.", str(error)),
                ])

        self.app.background(lambda: engine.save_report(
            path, run, columns, groups[reference], groups[comparison] if comparison is not None else None,
            threshold, writer=writer,
        ), finished)
