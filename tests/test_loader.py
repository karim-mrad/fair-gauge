import pandas as pd
import pytest
from fair_gauge.config import MissingDataPolicy
from fair_gauge.io.loader import HeaderRepair, load_csv, profile_dataset, read_csv_for_inspection


def test_load_csv(tmp_path):
    df = pd.DataFrame({
        "income": [40000, 60000, 80000],
        "region": ["North", "South", "North"],
        "approved": [0, 1, 1]
    })

    file_path = tmp_path / "sample.csv"
    df.to_csv(file_path, index=False)

    loaded_df = load_csv(file_path)

    assert loaded_df.shape == (3, 3)
    assert "region" in loaded_df.columns


def test_profile_preserves_source_values_and_counts_tokens(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text('"Home, district",Income,Code\nNorth,3,001\nNorth,?,002\nNA, ,003\n', encoding="utf-8-sig")
    raw = load_csv(path)
    profile = profile_dataset(raw)
    assert (profile.row_count, profile.column_count) == (3, 3)
    assert profile.columns.column.tolist() == ["Home, district", "Income", "Code"]
    district, income, code = profile.columns.to_dict("records")
    assert district["missing_count"] == 1 and district["missing_fraction"] == pytest.approx(1/3)
    assert district["distinct_count"] == 1 and district["frequencies"] == {"North": 2}
    assert income["inferred_type"] == "numeric" and income["missing_tokens"] == {"?": 1, " ": 1}
    assert code["inferred_type"] == "categorical" and "001" in code["frequencies"]
    pd.testing.assert_frame_equal(profile.preview, raw)
    policy = MissingDataPolicy(column_tokens={"Home, district": ("",)})
    assert profile_dataset(raw, policy).columns.iloc[0].missing_count == 0


@pytest.mark.parametrize(("body", "message"), [
    ("", "empty"), ("x,y\n", "no data"), ("x,x\na,b\n", "duplicate"),
    ('"x,y", \na,b\n', "blank"), ("x,y\na\n", "fields"),
    ('x,y\n"unterminated,b\n', "Could not read"),
])
def test_csv_rejects_bad_headers_and_records(tmp_path, body, message):
    path = tmp_path / "bad.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_csv(path)


def test_csv_paths_encoding_and_bounded_preview(tmp_path):
    with pytest.raises(ValueError, match="Could not read"):
        load_csv(tmp_path / "absent.csv")
    with pytest.raises(ValueError, match=".csv"):
        load_csv(tmp_path / "bad.txt")
    path = tmp_path / "second.csv"
    path.write_bytes(("ville;prix\n" + "Café;2\n" * 7).encode("cp1252"))
    with pytest.raises(ValueError, match="utf-8"):
        load_csv(path)
    profile = profile_dataset(load_csv(path, delimiter=";", encoding="cp1252"))
    assert profile.row_count == 7 and len(profile.preview) == 5
    assert profile.columns.iloc[0].frequencies == {"Café": 7}


def test_csv_delimiter_must_describe_one_character(tmp_path):
    path = tmp_path / "semicolons.csv"
    path.write_text("group;score\nNorth;5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="single-character CSV delimiter"):
        load_csv(path, delimiter=";;")
    frame = load_csv(path, delimiter=";")
    assert frame.to_dict("records") == [{"group": "North", "score": "5"}]


def test_header_repair_checks_every_row_and_saves_a_distinct_copy(tmp_path):
    path = tmp_path / "source.csv"
    path.write_bytes((
        'score,"score", ,"score",score_2,"Town, district"\r\n'
        '01,01,"Montréal\rCentre",01,n,A\r\n'
        + "02,02,,02,n,B\r\n" * 4
        + "03,03,,09,n,C\r\n"
    ).encode("utf-8"))
    original = path.read_bytes()
    repair = read_csv_for_inspection(path)
    assert isinstance(repair, HeaderRepair)
    assert [(issue.position, issue.suggestion, issue.identical_to) for issue in repair.issues] == [
        (1, "score", None), (2, "score_3", 1), (3, "column_3", None), (4, "score_4", None),
    ]
    with pytest.raises(ValueError, match="has no identical copy"):
        repair.prepare({2: None, 3: "notes", 4: None})
    with pytest.raises(ValueError, match="duplicate"):
        repair.prepare({2: None, 3: "score_2", 4: "revised"})
    with pytest.raises(ValueError, match="blank"):
        repair.prepare({2: None, 3: "  ", 4: "revised"})

    cleaned = repair.prepare({2: None, 3: "notes", 4: "revised"})
    with pytest.raises(ValueError, match="different filename"):
        cleaned.save(path)
    output = tmp_path / "cleaned.csv"
    cleaned.save(output)
    assert path.read_bytes() == original
    pd.testing.assert_frame_equal(load_csv(output), cleaned.data)
    assert cleaned.data.columns.tolist() == ["score", "notes", "revised", "score_2", "Town, district"]
    assert cleaned.data.iloc[0].tolist() == ["01", "Montréal\rCentre", "01", "n", "A"]
    assert [(change.position, change.new_name, change.identical_to) for change in cleaned.changes] == [
        (2, None, 1), (3, "notes", None), (4, "revised", None),
    ]


def test_header_repair_still_rejects_malformed_records(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("header,header\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fields"):
        read_csv_for_inspection(path)
