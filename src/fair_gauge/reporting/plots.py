"""Render audit charts from recorded results using the offline Agg backend."""

from collections.abc import Iterator
from io import BytesIO
from math import ceil, nan

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from ..results import AuditResult, ConfusionCounts, PerformanceSummary, ThresholdResult


_INK = "#182a3a"
_MUTED = "#52657a"
_GRID = "#dde5eb"
_BLUE = "#215d99"
_TEAL = "#167565"
_ORANGE = "#a54b17"


def group_label(values: dict | None) -> str:
    return " / ".join(f"{column} = {value}" for column, value in (values or {}).items())


def cutoff_label(result: AuditResult, cutoff: float) -> str:
    operator = result.metadata.get("threshold_exploration", {}).get("operator")
    return f"{operator} {cutoff}" if operator else f"Cutoff {cutoff}"


def _axes(height: float):
    figure = Figure(figsize=(7.1, height), dpi=155, layout="constrained", facecolor="white")
    axes = figure.add_subplot()
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["bottom", "left"]].set_color(_GRID)
    axes.tick_params(colors=_MUTED, labelsize=9, length=0)
    return figure, axes


def _confusion_matrix(counts: ConfusionCounts) -> Figure:
    figure, axes = _axes(2.7)
    matrix = [
        [counts.true_negatives, counts.false_positives],
        [counts.false_negatives, counts.true_positives],
    ]
    maximum = max(1, *(value for row in matrix for value in row))
    axes.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
    axes.set_xticks([0, 1], ["Class 0", "Class 1"])
    axes.set_yticks([0, 1], [f"Class 0 (n={sum(matrix[0])})", f"Class 1 (n={sum(matrix[1])})"])
    axes.set_xlabel("Predicted class", color=_INK)
    axes.set_ylabel("Observed outcome", color=_INK)
    axes.set_title("Confusion matrix", loc="left", color=_INK, weight="bold", pad=12)
    for row, values in enumerate(matrix):
        for column, value in enumerate(values):
            axes.text(
                column, row, f"{value:,}", ha="center", va="center", fontsize=13,
                color="white" if value / maximum >= 0.65 else _INK,
            )
    return figure


def _label_part(text: object, limit: int) -> str:
    value = " ".join(str(text).split())
    if len(value) <= limit:
        return value
    return f"{value[:limit - 9]}...{value[-6:]}"


def _selection_rates(groups: list[PerformanceSummary], title: str) -> Figure:
    labels = []
    for summary in groups:
        label = group_label(summary.group_values)
        if len(label) > 39:
            label = "\n".join(
                f"{_label_part(name, 16)} = {_label_part(value, 22)}"
                for name, value in summary.group_values.items()
            )
        labels.append(f"{label} (n={summary.row_count:,})")
    lines = max(label.count("\n") + 1 for label in labels)
    figure, axes = _axes(1.65 + (0.38 + 0.12 * (lines - 1)) * len(groups))
    axes.set_title(title, loc="left", color=_INK, weight="bold", pad=10)
    for position, summary in enumerate(groups):
        rate = summary.rates.get("selection_rate")
        annotation = "Unavailable"
        if rate is not None and rate.value is not None:
            if rate.interval is not None:
                axes.hlines(position, rate.interval.lower, rate.interval.upper, color=_BLUE, linewidth=2)
            axes.scatter(rate.value, position, color=_BLUE, s=32, zorder=3)
            annotation = f"{rate.numerator:,}/{rate.denominator:,}"
        axes.text(1.035, position, annotation, va="center", color=_MUTED, fontsize=9)
    axes.set_yticks(range(len(groups)), labels, parse_math=False)
    axes.set_ylim(len(groups) - 0.5, -0.5)
    axes.set_xlim(-0.03, 1.32)
    axes.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes.xaxis.set_major_formatter(PercentFormatter(1))
    axes.set_xlabel("Positive prediction rate and available confidence intervals", color=_INK, fontsize=9)
    axes.set_axisbelow(True)
    axes.grid(axis="x", color=_GRID)
    return figure


def _cutoff_comparison(result: AuditResult, alternatives: list[ThresholdResult], title: str) -> Figure:
    figure, axes = _axes(3.45)
    comparisons = [result, *alternatives]
    ticks = [f"Baseline\nn={result.overall.row_count:,}"]
    for entry in alternatives:
        label = cutoff_label(result, entry.threshold)
        if len(label) > 17:
            label = label[:14] + "..."
        ticks.append(f"{label}\nn={entry.overall.row_count:,}")

    selection = []
    accuracy = []
    parity = []
    for entry in comparisons:
        selection_rate = entry.overall.rates.get("selection_rate")
        accuracy_rate = entry.overall.rates.get("accuracy")
        gap = next((item for item in entry.disparities if item.metric == "demographic_parity_difference"), None)
        selection.append(selection_rate.value if selection_rate is not None else None)
        accuracy.append(accuracy_rate.value if accuracy_rate is not None else None)
        parity.append(gap.value if gap is not None else None)
    for label, values, marker, color, offset in (
        ("Selection rate", selection, "o", _BLUE, -0.12),
        ("Accuracy", accuracy, "s", _TEAL, 0.0),
        ("Demographic parity gap", parity, "^", _ORANGE, 0.12),
    ):
        if any(value is not None for value in values):
            axes.plot(
                [index + offset for index in range(len(ticks))],
                [nan if value is None else value for value in values],
                label=label, linestyle="none", marker=marker, markersize=6, color=color,
            )
    axes.set_xticks(range(len(ticks)), ticks)
    axes.set_xlim(-0.45, len(ticks) - 0.55)
    axes.set_ylim(-0.045, 1.045)
    axes.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axes.set_ylabel("Metric value", color=_INK)
    axes.set_xlabel("Positive cutoff rules on the original score scale. Missing marks indicate unavailable estimates.",
                    color=_MUTED, fontsize=8)
    axes.set_title(title, loc="left", color=_INK, weight="bold", pad=25)
    axes.grid(axis="y", color=_GRID)
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncols=3, frameon=False, fontsize=8)
    return figure


def audit_plots(result: AuditResult) -> Iterator[tuple[str, Figure]]:
    """Yield only the charts supported by the recorded audit."""
    counts = result.overall.confusion_counts
    if counts is not None:
        yield "confusion-matrix.png", _confusion_matrix(counts)

    groups = result.by_group
    intersection = any(len(summary.group_values or {}) > 1 for summary in groups)
    group_kind = "intersection" if intersection else "subgroup"
    group_pages = ceil(len(groups) / 10)
    for start in range(0, len(groups), 10):
        page = start // 10 + 1
        suffix = f"-{page:02d}" if group_pages > 1 else ""
        title = f"Selection rates by {group_kind}"
        if suffix:
            title += f" ({page}/{group_pages})"
        yield f"{group_kind}-selection-rates{suffix}.png", _selection_rates(groups[start:start + 10], title)

    alternatives = result.threshold_results
    cutoff_pages = ceil(len(alternatives) / 6)
    for start in range(0, len(alternatives), 6):
        page = start // 6 + 1
        suffix = f"-{page:02d}" if cutoff_pages > 1 else ""
        title = "Exploratory cutoff comparisons"
        if suffix:
            title += f" ({page}/{cutoff_pages})"
        yield f"cutoff-comparison{suffix}.png", _cutoff_comparison(result, alternatives[start:start + 6], title)


def plot_png(figure: Figure) -> bytes:
    buffer = BytesIO()
    FigureCanvasAgg(figure).print_png(buffer)
    return buffer.getvalue()
