import pandas as pd
import pytest

from fair_gauge.core.intersections import summarize_by_intersection


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_rejects_infinite_values_in_a_sensitive_column(value):
    evaluation_df = pd.DataFrame({
        "district": ["North", "South"], "band": [1.0, value], "y_pred": [1, 0]
    })
    with pytest.raises(ValueError, match="band"):
        summarize_by_intersection(evaluation_df, ["district", "band"])


def test_summarize_by_intersection_uses_observed_column_combinations():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "North"],
        "employment_type": pd.Categorical(
            ["Full-time", "Part-time", "Full-time", "Full-time"]
        ),
        "y_pred": [1, 1, 0, 0],
    })

    summaries = summarize_by_intersection(
        evaluation_df, ["district", "employment_type"]
    )

    north_full, north_part, south_full = summaries
    assert north_full.group_values == {
        "district": "North",
        "employment_type": "Full-time",
    }
    assert north_full.row_count == 2
    assert north_full.rates["selection_rate"].value == 0.5

    assert north_part.group_values == {
        "district": "North",
        "employment_type": "Part-time",
    }
    assert north_part.rates["selection_rate"].value == 1.0

    assert south_full.group_values == {
        "district": "South",
        "employment_type": "Full-time",
    }
    assert south_full.rates["selection_rate"].value == 0.0
    assert sum(summary.row_count for summary in summaries) == len(evaluation_df)

def test_summarize_by_intersection_keeps_rare_three_column_groups():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "North", "South", "South"],
        "employment_type": ["Full-time"] * 3 + ["Part-time"] * 2,
        "shift": ["Day", "Day", "Night", "Day", "Day"],
        "y_true": [1, 0, 0, 1, 0],
        "y_pred": [1, 0, 1, 0, 0],
    })

    summaries = summarize_by_intersection(
        evaluation_df, ["district", "employment_type", "shift"]
    )

    north_day, north_night, south_day = summaries

    assert north_day.group_values == {
        "district": "North",
        "employment_type": "Full-time",
        "shift": "Day",
    }
    assert north_day.row_count == 2

    assert north_night.group_values == {
        "district": "North",
        "employment_type": "Full-time",
        "shift": "Night",
    }
    assert north_night.row_count == 1
    assert north_night.rates["fpr"].numerator == 1
    assert north_night.rates["fpr"].denominator == 1
    assert north_night.rates["fpr"].value == 1.0
    assert north_night.rates["tpr"].denominator == 0
    assert north_night.rates["tpr"].value is None

    assert south_day.row_count == 2
    assert sum(summary.row_count for summary in summaries) == len(evaluation_df)


@pytest.mark.parametrize(("columns", "message"), [
    ([], "Select one to three sensitive columns"),
    (["district", "district"], "Sensitive columns must be distinct"),
])
def test_grouping_rejects_empty_or_repeated_attribute_lists(columns, message):
    with pytest.raises(ValueError, match=message):
        summarize_by_intersection(pd.DataFrame({"district": ["North"], "y_pred": [1]}), columns)


def test_grouping_accepts_legacy_scalar_keys(monkeypatch):
    groupby = pd.DataFrame.groupby

    def legacy_groupby(frame, *args, **kwargs):
        for key, group in groupby(frame, *args, **kwargs):
            yield key[0] if isinstance(key, tuple) else key, group

    monkeypatch.setattr(pd.DataFrame, "groupby", legacy_groupby)
    data = pd.DataFrame({"district": ["North", "South", "North"], "y_pred": [1, 1, 0]})
    north, south = summarize_by_intersection(data, ["district"])
    assert north.group_values == {"district": "North"}
    assert north.rates["selection_rate"].value == 0.5
    assert south.group_values == {"district": "South"}
    assert south.rates["selection_rate"].value == 1.0
