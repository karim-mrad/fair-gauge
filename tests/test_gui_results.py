from unittest.mock import Mock

from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.gui import engine_adapter, results_view
from fair_gauge.io.validation import validate_dataset


def test_overview_confusion_counts_switch_breakdowns_independently(tmp_path, monkeypatch):
    path = tmp_path / "applications.csv"
    path.write_text(
        "Decision,Outcome,Region,Employment,Channel\n"
        "1,1,North,Salaried,Web\n1,0,North,Salaried,Web\n"
        "0,0,South,Contract,Branch\n0,1,South,Contract,Branch\n"
        "1,1,,Salaried,Web\n",
        encoding="utf-8",
    )
    dataset = engine_adapter.open_and_profile(path)
    config = AuditConfig(
        ["Region", "Employment", "Channel"], target_column="Outcome", prediction_column="Decision",
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    checked = validate_dataset(dataset.data, config)
    app = Mock(run=engine_adapter.run_existing_engine(dataset, config, checked))
    table = Mock()
    monkeypatch.setattr(results_view.tk, "StringVar", Mock())
    monkeypatch.setattr(results_view.tk, "Frame", Mock())
    monkeypatch.setattr(results_view, "card", Mock(return_value=(None, object())))
    monkeypatch.setattr(results_view, "data_table", table)
    view = results_view.ResultsView(app)
    choose = Mock()
    monkeypatch.setattr(view, "_choose", choose)
    view.columns = ("Region",)
    exploration = object()
    view.threshold = exploration

    view._confusion_panel(object())
    _, caption, options, selected, select = choose.call_args.args
    assert caption == "Group By"
    assert options == [
        "All analyzed rows", "Region", "Employment", "Channel", "Region · Employment", "Region · Channel",
        "Employment · Channel", "Region · Employment · Channel",
    ]
    assert selected == 0
    assert table.call_args.args[2] == [("All analyzed rows", "4", "1", "1", "1", "1")]

    select(1)
    assert table.call_args.args[2] == [
        ("Region = North", "2", "1", "1", "0", "0"), ("Region = South", "2", "0", "0", "1", "1"),
    ]
    select(7)
    assert table.call_args.args[2] == [
        ("Region = North · Employment = Salaried · Channel = Web", "2", "1", "1", "0", "0"),
        ("Region = South · Employment = Contract · Channel = Branch", "2", "0", "0", "1", "1"),
    ]
    view._confusion_panel(object())
    assert choose.call_args.args[3] == 7
    assert view.columns == ("Region",)
    assert view.threshold is exploration
    view.reset()
    view._confusion_panel(object())
    assert choose.call_args.args[3] == 0


def test_multiple_sensitive_attributes_default_to_their_combination(tmp_path, monkeypatch):
    path = tmp_path / "applications.csv"
    path.write_text(
        "Decision,Outcome,Region,Channel\n"
        "1,1,North,Web\n1,0,North,Web\n0,0,South,Branch\n0,1,South,Branch\n",
        encoding="utf-8",
    )
    dataset = engine_adapter.open_and_profile(path)
    config = AuditConfig(["Region", "Channel"], target_column="Outcome", prediction_column="Decision")
    checked = validate_dataset(dataset.data, config)
    app = Mock(run=engine_adapter.run_existing_engine(dataset, config, checked))
    monkeypatch.setattr(results_view.tk, "StringVar", Mock())
    view = results_view.ResultsView(app)

    view.restore_session_state({})
    assert view.columns == ("Region", "Channel")
    view.restore_session_state({"tab": "Model explanation"})
    assert results_view.TABS[view.tab] == "Model Explanation"

    choose = Mock()
    monkeypatch.setattr(view, "_choose", choose)
    view.columns = ("Region",)
    view._breakdown_picker(object())
    assert choose.call_args.args[2] == ["Region", "Channel", "Region · Channel"]
    assert choose.call_args.kwargs["default"] == 2
