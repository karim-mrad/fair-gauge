"""Exercise the redesigned desktop workflow using its real controls."""

import json
from threading import Event, get_ident
from time import monotonic, sleep
from zipfile import ZipFile

import pandas as pd
import pytest
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression
from skops.io import dump

tk = pytest.importorskip("tkinter", reason="The desktop tests require Tcl/Tk.")
from tkinter import ttk

from fair_gauge.gui import app as desktop, engine_adapter
from fair_gauge.gui.session import Session, save_session
from fair_gauge.gui.widgets import INK, WHITE
from fair_gauge.io.model_loader import ModelInspection


@pytest.fixture
def app():
    try:
        window = desktop.AuditApp()
    except tk.TclError as error:
        if "init.tcl" in str(error) or "display" in str(error).lower():
            pytest.skip(f"Desktop Tk is unavailable: {error}")
        raise

    errors = []
    window.report_callback_exception = lambda _kind, error, _trace: errors.append(error)
    try:
        window.attributes("-alpha", 0)
        window.update()
        yield window
    finally:
        window.destroy()
    assert errors == []


def _widgets(parent, kind):
    for child in parent.winfo_children():
        if isinstance(child, kind):
            yield child
        yield from _widgets(child, kind)


def _button(parent, title):
    return next(widget for widget in _widgets(parent, ttk.Button) if widget.cget("text") == title)


def _finish(app, pending):
    deadline = monotonic() + 20
    while pending() and monotonic() < deadline:
        app.update()
        sleep(.01)
    app.update()
    assert not pending()


def _open(app, monkeypatch, path):
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(path))
    app.open_csv()
    app.go(1)


def _map(app, mode, **values):
    app.go(1)
    app.mode_buttons[desktop.MODES.index(mode)].invoke()
    for key, value in values.items():
        app.form[key].set(value)


def _run(app):
    _button(app.footer_actions, "Continue to review").invoke()
    assert app.step == 2, app.mapping_issue
    _button(app.footer_actions, "Validate setup").invoke()
    assert app.validated is not None, app.review_error
    _button(app.footer_actions, "Run audit").invoke()
    _finish(app, lambda: app.busy)
    assert app.step == 3 and not app.stale, app.run_error
    return app.run


def _explain(app, row):
    app.results.tab_buttons[1].invoke()
    view = app.results.cases
    view.source_row.set(str(row))
    view.explain_button.invoke()
    _finish(app, lambda: view.pending is not None)
    assert not view.error
    assert view.explanation[0] == row
    return view.explanation[1]


def _explain_model(app):
    _button(app, "Model explanation").invoke()
    _button(app.results.content, "Explain model").invoke()
    _finish(app, lambda: app.results.model_pending is not None)
    assert not app.results.model_error
    assert list(_widgets(app.results.content, ttk.Treeview))
    return app.results.model_summary


def _export(app, monkeypatch, title, path):
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_options: str(path))
    _button(app.footer_actions, title).invoke()
    _finish(app, lambda: app.results.exporting)
    assert path.is_file()
    return path


def _pdf_text(path):
    return " ".join(" ".join(page.extract_text() for page in PdfReader(path).pages).split())


def test_data_preview_pages_through_source_rows(app, monkeypatch, tmp_path):
    path = tmp_path / "rows.csv"
    pd.DataFrame({"name": [f"row-{index}" for index in range(1, 206)]}).to_csv(path, index=False)
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(path))
    app.open_csv()

    def visible_rows():
        preview, profile = _widgets(app.body.inner, ttk.Treeview)
        for table in (preview, profile):
            assert str(table.cget("style")) == "Divided.Treeview"
            assert all(str(table.column(column, "anchor")) == "w" for column in table["columns"])
        assert tuple(map(str, profile.item("0", "values"))) == ("name", "categorical", "0", "205")
        return [preview.item(row, "values")[0] for row in preview.get_children()]

    previous = _button(app.body.inner, "Previous")
    next_page = _button(app.body.inner, "Next")
    assert previous.instate(["disabled"])
    assert visible_rows() == [f"row-{index}" for index in range(1, 101)]
    next_page.invoke()
    assert visible_rows() == [f"row-{index}" for index in range(101, 201)]
    next_page.invoke()
    assert visible_rows() == [f"row-{index}" for index in range(201, 206)]
    assert next_page.instate(["disabled"])
    assert any(widget.cget("text") == "Rows 201–205 of 205" for widget in _widgets(app.body.inner, tk.Label))
    previous.invoke()
    assert visible_rows() == [f"row-{index}" for index in range(101, 201)]

    app.open_csv()
    assert _button(app.body.inner, "Previous").instate(["disabled"])
    assert visible_rows()[0] == "row-1"

    path.write_text("name\nonly row\n", encoding="utf-8")
    app.open_csv()
    assert not {"Previous", "Next"} & {button.cget("text") for button in _widgets(app.body.inner, ttk.Button)}


def test_desktop_selected_dropdown_value_stays_readable_with_focus(app, monkeypatch, tmp_path):
    path = tmp_path / "dropdown.csv"
    path.write_text("prediction\nYes\nNo\n", encoding="utf-8")
    _open(app, monkeypatch, path)

    field = app.field_widgets["prediction"]
    field.current(1)
    field.event_generate("<<ComboboxSelected>>")
    field.focus_force()
    app.update()

    assert field.get() == "prediction"
    assert field.instate(("readonly", "focus"))
    style = ttk.Style(app)
    assert style.lookup(field.winfo_class(), "fieldbackground", field.state()) == WHITE
    assert style.lookup(field.winfo_class(), "foreground", field.state()) == INK


def test_desktop_refreshes_suggested_labels_when_mapping_changes(app, monkeypatch, tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("wrong,predicted,observed,multiclass\n"
                    "Yes,Approved,1,A\nNo,Denied,0,B\nYes,Approved,1,C\n", encoding="utf-8")
    _open(app, monkeypatch, path)

    def select(field, column):
        widget = app.field_widgets[field]
        widget.set(column)
        widget.event_generate("<<ComboboxSelected>>")

    def labels():
        return app.form["positive"].get(), app.form["negative"].get()

    select("prediction", "wrong")
    assert labels() == ("Yes", "No")
    select("prediction", "predicted")
    assert labels() == ("Approved", "Denied")
    select("target", "observed")
    assert labels() == ("1", "0")
    select("prediction", "wrong")
    assert labels() == ("1", "0")
    select("target", app.none)
    assert labels() == ("Yes", "No")
    select("prediction", "multiclass")
    assert labels() == ("", "")
    select("prediction", "predicted")
    app.mode_buttons[desktop.MODES.index("Scores only")].invoke()
    assert labels() == ("", "")
    app.mode_buttons[desktop.MODES.index("Labels only")].invoke()
    assert labels() == ("Approved", "Denied")

    app.field_widgets["positive"].delete(0, "end")
    app.field_widgets["positive"].insert(0, "No")
    select("prediction", "wrong")
    assert labels() == ("No", "")


def test_desktop_review_only_shows_feedback_panels_when_populated(app, monkeypatch, tmp_path):
    path = tmp_path / "missing.csv"
    path.write_text("group,prediction\nNorth,Yes\nSouth,No\nNorth,?\n", encoding="utf-8")
    _open(app, monkeypatch, path)
    _map(app, "Labels only", prediction="prediction", group1="group", positive="Yes", negative="No")
    _button(app.footer_actions, "Continue to review").invoke()

    assert app.step == 2
    assert not app.review_outcome.winfo_manager()
    assert not app.review_status.winfo_manager()

    _button(app.footer_actions, "Validate setup").invoke()
    assert app.review_field == "missing"
    assert app.review_status.winfo_manager() == "pack"
    assert not app.review_outcome.winfo_manager()

    app.form["missing"].set("exclude")
    assert not app.review_status.winfo_manager()

    _button(app.footer_actions, "Validate setup").invoke()
    assert app.validated is not None
    assert app.review_outcome.winfo_manager() == "pack"
    assert not app.review_status.winfo_manager()

    app.form["confidence"].set("90%")
    assert app.validated is None
    assert not app.review_outcome.winfo_manager()


def test_desktop_reviews_and_exports_the_observed_outcome_fallback(app, monkeypatch, tmp_path):
    path = tmp_path / "outcomes.csv"
    path.write_text("group,decision,outcome\nA,Approved,Approved\nB,Denied,Pending\nA,Approved,Pending\nB,Denied,?\n",
                    encoding="utf-8")
    _open(app, monkeypatch, path)
    _map(app, "Labels only", group1="group", prediction="decision", positive="Approved")
    assert not app.outcome_mapping_row.winfo_manager()

    app.form["target"].set("outcome")
    app.field_widgets["target"].event_generate("<<ComboboxSelected>>")
    assert app.outcome_mapping_row.winfo_manager() == "pack"
    app.form["outcome_mapping"].set(desktop.OUTCOME_MAPPING_LABELS["other_positive"])
    app.field_widgets["outcome_mapping"].event_generate("<<ComboboxSelected>>")
    assert app.negative_label_caption.cget("text") == "Negative label *"
    _button(app.footer_actions, "Continue to review").invoke()
    assert app.step == 1
    assert "Negative label" in app.field_errors["negative"].cget("text")

    app.form["outcome_mapping"].set(desktop.OUTCOME_MAPPING_LABELS["other_negative"])
    app.field_widgets["outcome_mapping"].event_generate("<<ComboboxSelected>>")
    assert app.negative_label_caption.cget("text") == "Negative label"
    assert "outcome_label" not in app.field_widgets
    app.form["missing"].set("exclude")

    _button(app.footer_actions, "Continue to review").invoke()
    _button(app.footer_actions, "Validate setup").invoke()
    assert app.validated is not None, app.review_error
    table = next(_widgets(app.review_outcome, ttk.Treeview))
    assert table.heading("1", "text") == "Rows assigned to Negative"
    assert table.item("0", "values") == ("'Pending'", "2")

    _button(app.footer_actions, "Run audit").invoke()
    _finish(app, lambda: app.busy)
    assert app.run.rows.y_pred.tolist() == [1, 0, 1]
    assert app.run.rows.y_true.tolist() == [1, 0, 0]
    report = _export(app, monkeypatch, "Export PDF", tmp_path / "outcomes.pdf")
    assert "'Approved' maps to Positive. All other nonmissing values map to Negative." in _pdf_text(report)


def test_desktop_runs_explains_and_exports_all_prediction_sources(app, monkeypatch, tmp_path):
    data = pd.DataFrame({
        "district": ["North", "North", "South", "South"] * 4,
        "outcome": [0, 1] * 8,
        "recorded": [1, 0, 0, 1] * 4,
        "score": [.2, .6, .4, .8] * 4,
        "amount": [value for index in range(8) for value in (index, index + 50)],
        "channel": ["web", "office"] * 8,
    })
    csv = tmp_path / "input.csv"
    data.to_csv(csv, index=False)
    _open(app, monkeypatch, csv)
    _map(app, "Labels only", prediction="recorded", group1="district", positive="1", negative="0")
    run = _run(app)
    assert run.baseline.overall.confusion_counts is None
    assert run.baseline.overall.rates["selection_rate"].numerator == 8
    assert "Verified feature effects require" in _explain(app, 1).feature_evidence_message
    _button(app, "Model explanation").invoke()
    assert not list(_widgets(app.results.content, ttk.Treeview))
    assert "requires a fitted model" in run.audit.explain_model().text
    report = _export(app, monkeypatch, "Export JSON", tmp_path / "audit.json")
    assert "technical" not in json.loads(report.read_text(encoding="utf-8"))

    _map(app, "Labels + scores", score="score", target="outcome", scale="Probability (0–1)")
    run = _run(app)
    app.results.tab_buttons[3].invoke()
    app.results.cutoff.set("0.7")
    _button(app.results.content, "Apply cutoff").invoke()
    _finish(app, lambda: app.results.exploring)
    assert app.results.threshold.threshold_results[0].overall.rates["selection_rate"].numerator == 4
    assert _explain(app, 1).technical_view["decision_trace"]["applied_cutoff"] is None
    pdf = _export(app, monkeypatch, "Export PDF", tmp_path / "audit.pdf")
    assert "Positive when score >= 0.7" in _pdf_text(pdf)
    charts = _export(app, monkeypatch, "Export charts", tmp_path / "charts.zip")
    with ZipFile(charts) as archive:
        assert set(archive.namelist()) == {
            "confusion-matrix.png", "subgroup-selection-rates.png", "cutoff-comparison.png",
        }

    _map(app, desktop.TRAIN_MODE, algorithm="Decision Tree", holdout="25",
         explanation_background="Smaller sample (8 rows)")
    app.field_widgets["features"].invoke()
    feature_dialog, = (child for child in app.winfo_children() if isinstance(child, tk.Toplevel))
    options = dict(zip((column for column in data if column != "outcome"),
                       _widgets(feature_dialog, ttk.Combobox), strict=True))
    options["amount"].set("Numeric")
    options["channel"].set("Categorical")
    _button(feature_dialog, "Use features").invoke()
    trained = _run(app)
    assert len(trained.rows) == 4
    assert trained.baseline.metadata["training_split"]["training_rows"] == 12
    assert trained.baseline.metadata["feature_types"] == {"amount": "numeric", "channel": "categorical"}
    assert trained.baseline.metadata["explanation_background"]["rows"] == 8
    row = int(trained.rows.index[0])
    case = _explain(app, row)
    assert case.technical_view["verification"] == "fitted_model_replayed"
    assert "Reference-based Shapley" in next(_widgets(app.results.cases.evidence, tk.Text)).get("1.0", "end")
    case_path = tmp_path / "trained-case.json"
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_options: str(case_path))
    _button(app.results.cases.evidence, "Save case JSON…").invoke()
    saved = json.loads(case_path.read_text(encoding="utf-8"))
    assert saved["source_row_id"] == row
    assert saved["plain_language"] == case.text
    assert saved["technical"] == case.technical_view
    excluded = next(i for i in range(1, 17) if i not in trained.rows.index)
    app.results.cases.explain(excluded)
    assert "outside this audit" in app.results.cases.error
    trained_summary = _explain_model(app)
    assert trained_summary.explained_rows == 4
    assert {item.feature for item in trained_summary.ranked_features} == {"amount", "channel"}

    fitted_input = data[["amount"]]
    model = LogisticRegression().fit(fitted_input, data["outcome"])
    artifact = tmp_path / "fitted.skops"
    dump(model, artifact)
    _map(app, desktop.IMPORT_MODE, positive="0", negative="1")
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(artifact))
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *_args, **_options: True)
    app.field_widgets["model_path"].invoke()
    _finish(app, lambda: app.busy)
    imported = _run(app)
    assert imported.baseline.metadata["prediction_source"] == "imported_model"
    assert imported.baseline.metadata["explanation_background"]["source"] == "audit_background"
    assert imported.baseline.metadata["explanation_background"]["rows"] == 8
    assert imported.rows["y_pred"].tolist() == (model.predict(fitted_input) == 0).astype(int).tolist()
    assert _explain(app, 3).technical_view["verification"] == "fitted_model_replayed"
    imported_summary = _explain_model(app)
    assert imported_summary.explained_rows == len(data)
    assert imported_summary.ranked_features[0].feature == "amount"
    _button(app.results.content, "Compare group effects").invoke()
    _finish(app, lambda: app.results.group_pending is not None)
    assert app.results.group_error is None
    _, group_summary = app.results.group_summary
    assert group_summary.comparison_counts == group_summary.reference_counts == (8, 8, 8)
    assert group_summary.ranked_features[0].feature == "amount"

    session_path = tmp_path / "import.fair-gauge-session.json"
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_options: str(session_path))
    app.save_session()
    assert json.loads(session_path.read_text(encoding="utf-8"))["format"] == "fair-gauge-session"
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(session_path))
    app.open_session()
    assert app.step == 1 and app.form["mode"].get() == desktop.IMPORT_MODE
    assert app.model_artifact is None and app.run is None
    assert f"Review and reselect {artifact.name}" in app.model_name.cget("text")


def test_desktop_scores_only_and_stale_case_completion(app, monkeypatch, tmp_path):
    csv = tmp_path / "scores.csv"
    csv.write_text("group,score,observed\nA,4,0\nA,5,1\nA,,1\nB,7,0\nB,1,1\n", encoding="utf-8")
    _open(app, monkeypatch, csv)
    _map(app, "Scores only", score="score", target="observed", group1="group", positive="1",
         negative="0", operator="<=", cutoff="5", missing="exclude", gap_method="Adjusted exact binomial")
    run = _run(app)
    assert run.rows.index.tolist() == [1, 2, 4, 5]
    assert run.baseline.metadata["gap_interval_method"] == "bonferroni_clopper_pearson"
    app.results.tab_buttons[1].invoke()
    case_view = app.results.cases
    panel = case_view.browser.master
    group, outcome = list(_widgets(panel, ttk.Combobox))
    group.current(1)
    group.event_generate("<<ComboboxSelected>>")
    outcome.set("False positives")
    outcome.event_generate("<<ComboboxSelected>>")
    tree = next(_widgets(case_view.browser, ttk.Treeview))
    assert [int(tree.item(item, "values")[0]) for item in tree.get_children()] == [1]
    tree.selection_set("0")
    app.update()
    assert case_view.source_row.get() == "1"
    assert _explain(app, 2).technical_view["decision_trace"]["rule_matches_prediction"] is True

    waiting, release = Event(), Event()
    worker_threads = []
    explain = engine_adapter.CompletedAudit.explain

    def delayed(actual_run, source_row):
        worker_threads.append(get_ident())
        waiting.set()
        if not release.wait(10):
            raise TimeoutError("The case test did not release the explainer.")
        return explain(actual_run, source_row)

    monkeypatch.setattr(engine_adapter.CompletedAudit, "explain", delayed)
    try:
        app.results.cases.explain(1)
        assert waiting.wait(2)
        assert app.results.cases.pending is not None
        _map(app, "Scores only", cutoff="4")
        assert app.stale
        assert worker_threads != [get_ident()]
    finally:
        release.set()
    _finish(app, lambda: app.results.cases.pending is not None)
    assert app.results.cases.explanation is None


def test_desktop_local_background_choices_and_case_export(app, monkeypatch, tmp_path):
    csv = tmp_path / "evaluation.csv"
    csv.write_text("region,outcome,amount\nA,0,1\nB,1,9\nA,0,2\nB,1,8\n", encoding="utf-8")
    fitted = LogisticRegression().fit(pd.DataFrame({"amount": [1, 2, 8, 9]}), [0, 0, 1, 1])
    model = tmp_path / "model.skops"
    dump(fitted, model)
    _open(app, monkeypatch, csv)
    _map(app, desktop.IMPORT_MODE, target="outcome", group1="region", positive="1", negative="0")
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(model))
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *_args, **_options: True)
    app.field_widgets["model_path"].invoke()
    _finish(app, lambda: app.busy)
    _run(app)

    default = _explain(app, 2)
    case_view = app.results.cases
    choice, group, entry = case_view.background_controls
    assert choice.get() == "Audit background"
    choice.set("Reference group")
    choice.event_generate("<<ComboboxSelected>>")
    case_view.explain_button.invoke()
    assert "Choose a reference group" in case_view.error
    group.set("region = A")
    grouped = _explain(app, 2)
    assert grouped.technical_view["attribution"]["background"]["source_row_ids"] == [1, 3]
    assert grouped.decision_trace == default.decision_trace

    choice, group, entry = case_view.background_controls
    choice.set("Specific reference cases")
    choice.event_generate("<<ComboboxSelected>>")
    entry.insert(0, "4, 1")
    selected = _explain(app, 2)
    assert "Reference source rows  1, 4" in next(_widgets(case_view.evidence, tk.Text)).get("1.0", "end")
    report = tmp_path / "case.json"
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_options: str(report))
    _button(case_view.evidence, "Save case JSON…").invoke()
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["technical"] == selected.technical_view
    assert saved["technical"]["attribution"]["background"]["source_row_ids"] == [1, 4]
    assert saved["audit"]["dataset_sha256"] == app.dataset.sha256


def test_declining_an_import_does_not_approve_model_types(app, monkeypatch, tmp_path):
    csv = tmp_path / "rows.csv"
    csv.write_text("region,amount\nNorth,1\nSouth,2\n", encoding="utf-8")
    _open(app, monkeypatch, csv)
    _map(app, desktop.IMPORT_MODE, positive="1", group1="region")
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(tmp_path / "model.skops"))
    monkeypatch.setattr(
        desktop, "inspect_model_details", lambda _path: ModelInspection("test-digest", ("example.ModelType",), None),
    )
    offered = []
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda _title, prompt, **_options: offered.append(prompt) or False)
    app.field_widgets["model_path"].invoke()
    _finish(app, lambda: app.busy)
    assert "example.ModelType" in offered[0]
    assert app.model_artifact is None
    _button(app.footer_actions, "Continue to review").invoke()
    assert app.step == 1
    assert "trusted fitted .skops" in app.field_errors["model_path"].cget("text")


def test_legacy_csv_session_reopens_with_model_defaults(app, monkeypatch, tmp_path):
    csv = tmp_path / "predictions.csv"
    csv.write_text("district,prediction\nA,1\nB,0\n", encoding="utf-8")
    settings = {key: value for key, value in app.defaults.items() if key not in desktop.NEW_SESSION_DEFAULTS}
    settings.update(mode="Labels only", prediction="prediction", group1="district", positive="1")
    path = tmp_path / "legacy.fairness-session.json"
    save_session(path, Session(csv, settings, step=2, advanced=False, validated=True, results=None))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format"] = "offline-fairness-audit-session"
    path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(path))

    app.open_session()

    assert app.step == 2
    assert app.validated is not None
    assert app.form["holdout"].get() == "20"
    assert app.form["review_limit_pp"].get() == ""
    _button(app.footer_actions, "Run audit").invoke()
    _finish(app, lambda: app.busy)
    assert app.step == 3 and app.run.rows.index.tolist() == [1, 2]


def test_session_with_a_different_outcome_match_reopens_at_mapping(app, monkeypatch, tmp_path):
    csv = tmp_path / "outcomes.csv"
    csv.write_text("group,decision,outcome\nA,1,Approved\nB,0,Pending\n", encoding="utf-8")
    settings = dict(app.defaults, mode="Labels only", prediction="decision", target="outcome", group1="group",
                    positive="1", negative="0", outcome_mapping=desktop.OUTCOME_MAPPING_LABELS["other_negative"],
                    outcome_label="Approved")
    path = tmp_path / "separate-outcome.fair-gauge-session.json"
    save_session(path, Session(csv, settings, step=2, advanced=False, validated=True, results=None))
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_options: str(path))

    app.open_session()
    app.update()

    assert app.step == 1
    assert app.validated is None
    assert app.form["positive"].get() == "1"
    assert "'Approved'" in app.field_errors["positive"].cget("text")


def test_desktop_repairs_headers_before_mapping_and_exports_the_log(app, monkeypatch, tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("region,score,,score\nA,4,first,4\nB,5,second,5\n", encoding="utf-8")
    original = source.read_bytes()
    _open(app, monkeypatch, source)
    assert app.step == 0 and app.dataset is None
    repair = app.header_repair
    assert list(repair.drops) == [4]
    assert [(issue.position, issue.name) for issue in repair.repair.issues] == [(2, "score"), (3, ""), (4, "score")]

    drop = next(control for control in _widgets(app.body.inner, ttk.Checkbutton)
                if control.cget("text") == "Drop copy of column 2")
    drop.invoke()
    repair.names[3].set("region")
    _button(app.footer_actions, "Save cleaned CSV…").invoke()
    assert "duplicate column names" in repair.error

    repair.names[3].set("notes")
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_options: str(source))
    _button(app.footer_actions, "Save cleaned CSV…").invoke()
    _finish(app, lambda: app.busy)
    assert "different filename" in repair.error
    assert app.header_repair is repair

    output = tmp_path / "cleaned.csv"
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_options: str(output))
    _button(app.footer_actions, "Save cleaned CSV…").invoke()
    _finish(app, lambda: app.busy)
    assert app.header_repair is None and app.dataset.path == output
    assert app.dataset.profile.columns.column.tolist() == ["region", "score", "notes"]
    assert source.read_bytes() == original
    _map(app, "Scores only", score="score", group1="region", positive="1", negative="0", cutoff="5")
    run = _run(app)
    assert run.rows["y_pred"].tolist() == [0, 1]
    report = _export(app, monkeypatch, "Export JSON", tmp_path / "audit.json")
    log = json.loads(report.read_text(encoding="utf-8"))["metadata"]["header_repair"]
    assert log == {
        "source_filename": "source.csv",
        "changes": [
            {"position": 3, "original_name": "", "new_name": "notes", "identical_to": None},
            {"position": 4, "original_name": "score", "new_name": None, "identical_to": 2},
        ],
    }


def test_desktop_shows_rate_counts_pairwise_ratios_and_equalized_odds(app, monkeypatch, tmp_path):
    csv = tmp_path / "decisions.csv"
    rows = [f"{group},{actual},{score}\n"
            for group, tp, fp in (("A", 60, 30), ("B", 50, 20))
            for actual, hits in ((1, tp), (0, fp))
            for score in [.8] * hits + [.4] * (100 - hits)]
    csv.write_text("group,actual,score\n" + "".join(rows), encoding="utf-8")
    _open(app, monkeypatch, csv)
    _map(app, "Scores only", score="score", target="actual", group1="group", positive="1",
         negative="0", cutoff="0.5", scale="Probability (0–1)")
    run = _run(app)
    view = app.results

    def table_with_heading(title):
        return next(tree for tree in _widgets(view.content, ttk.Treeview)
                    if any(tree.heading(key, "text") == title for key in tree["columns"]))

    def first_row(tree):
        return tuple(map(str, tree.item(tree.get_children()[0], "values")))

    view.tab_buttons[1].invoke()
    metric = view.selectors["group_metric"]
    metric.current(tuple(run.baseline.overall.rates).index("fpr"))
    metric.event_generate("<<ComboboxSelected>>")
    assert first_row(table_with_heading("False positives"))[2:5] == ("30", "100", "30.0%")

    view.tab_buttons[2].invoke()
    reference = view.selectors["reference"]
    reference.current(1)
    reference.event_generate("<<ComboboxSelected>>")
    pair = table_with_heading("Ratio")
    row = next(pair.item(item, "values") for item in pair.get_children()
               if pair.item(item, "values")[0] == "False-positive rate")
    assert row[1:5] == ("30.0% (30 / 100)", "20.0% (20 / 100)", "+10.0 pp", "1.5×")
    assert row[-1].endswith("×")
    assert first_row(table_with_heading("Recall (TP / observed positives)"))[1:] == (
        "60.0% (60 / 100)", "30.0% (30 / 100)",
    )

    pdf = _export(app, monkeypatch, "Export PDF", tmp_path / "ratios.pdf")
    assert "FPR ratio" in _pdf_text(pdf)
    assert "Equalized odds counts by group" in _pdf_text(pdf)
    json_path = _export(app, monkeypatch, "Export JSON", tmp_path / "ratios.json")
    estimates = {item["metric"]: item for item in json.loads(json_path.read_text(encoding="utf-8"))["disparities"]}
    fpr = estimates["fpr_ratio"]
    assert fpr["value"] == pytest.approx(1.5)
    assert fpr["interval"]["level"] == .95
    assert estimates["equalized_odds_difference"]["component_rates"][0]["rates"]["fpr"]["numerator"] == 30


def test_desktop_leaves_low_support_rates_out_of_gaps_and_can_include_them(app, monkeypatch, tmp_path):
    csv = tmp_path / "small.csv"
    # Group A has one observed negative, so its false-positive rate rests on one case.
    rows = [("A", 0, .2)] + [("A", 1, .8)] * 15 + [("A", 1, .3)] * 5
    rows += [("B", 0, .8)] * 6 + [("B", 0, .2)] * 6 + [("B", 1, .8)] * 16 + [("B", 1, .3)] * 4
    csv.write_text("group,actual,score\n" + "".join(f"{g},{a},{s}\n" for g, a, s in rows), encoding="utf-8")
    _open(app, monkeypatch, csv)
    _map(app, "Scores only", score="score", target="actual", group1="group", positive="1",
         negative="0", cutoff="0.5", scale="Probability (0–1)")
    run = _run(app)
    odds = next(item for item in run.baseline.disparities if item.metric == "equalized_odds_difference")
    assert [(item.group_values, item.rate, item.denominator) for item in odds.excluded_rates] == [
        ({"group": "A"}, "fpr", 1)]

    view = app.results
    view.tab_buttons[2].invoke()
    trees = list(_widgets(view.content, ttk.Treeview))
    left_out = next(tree for tree in trees if any(tree.heading(key, "text") == "Cases" for key in tree["columns"]))
    assert [tuple(map(str, left_out.item(item, "values"))) for item in left_out.get_children()] == [
        ("Equalized odds difference", "group = A", "False-positive rate", "1")]
    gaps = next(tree for tree in trees if any(tree.heading(key, "text") == "Note" for key in tree["columns"]))
    notes = {str(gaps.item(item, "values")[0]): str(gaps.item(item, "values")[-1]) for item in gaps.get_children()}
    # Without A's false-positive rate only one group remains, so the headline is undefined.
    assert notes["Equalized odds difference"].startswith("Fewer than two groups have at least 10 observed negatives")
    assert "Leaves out 1 low-support rate · all groups +50.0 pp" in notes["Equalized odds difference"]

    app.go(1)
    app.form["low_support"].set("Include in headline gaps")
    run = _run(app)
    assert run.config.exclude_low_support is False
    odds = next(item for item in run.baseline.disparities if item.metric == "equalized_odds_difference")
    assert odds.excluded_rates is None and odds.value == pytest.approx(0.5)
