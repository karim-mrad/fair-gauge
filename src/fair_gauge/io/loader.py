"""CSV ingestion and profiling before the user selects audit roles."""
import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
import pandas as pd

from fair_gauge.config import MissingDataPolicy
from fair_gauge.io.missing import missing_mask


def load_csv(file_path: str | Path, *, encoding: str = "utf-8-sig", delimiter: str = ",") -> pd.DataFrame:
    """Read quoted CSV records as original text. First record is always the required header.

    Defaults to UTF-8 with optional BOM and comma separation. Other encodings and
    single-character delimiters can be supplied. Empty physical records are skipped.
    Headerless text with a plausible first record is indistinguishable from a header.
    """
    return _read_csv(file_path, encoding, delimiter, require_valid_header=True)


def _validate_header(header):
    if any(not name.strip() for name in header):
        raise ValueError("The CSV header contains a blank column name.")
    if len(set(header)) != len(header):
        raise ValueError("The CSV header contains duplicate column names.")


def _read_csv(file_path, encoding, delimiter, *, require_valid_header):
    path = Path(file_path)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file: {path.name}")
    if len(delimiter) != 1:
        raise ValueError("Choose a single-character CSV delimiter.")
    try:
        with path.open(encoding=encoding, newline="") as stream:
            reader = csv.reader(stream, delimiter=delimiter, strict=True)
            records = (record for record in reader if record)
            header = next(records, None)
            if header is None:
                raise ValueError("The uploaded dataset is empty.")
            if require_valid_header:
                _validate_header(header)
            rows = []
            for record in records:
                if len(record) != len(header):
                    raise ValueError(f"CSV record ending on line {reader.line_num} has {len(record)} "
                                     f"fields; expected {len(header)}.")
                rows.append(record)
    except (OSError, UnicodeError, csv.Error, LookupError) as error:
        raise ValueError(f"Could not read {path.name} using {encoding}: {error}") from error
    if not rows:
        raise ValueError("The CSV has a header but no data rows.")
    return pd.DataFrame(rows, columns=header)


@dataclass(frozen=True)
class HeaderIssue:
    position: int  # One-based source column position.
    name: str
    suggestion: str
    identical_to: int | None


@dataclass(frozen=True)
class HeaderChange:
    position: int
    original_name: str
    new_name: str | None
    identical_to: int | None = None

    @property
    def description(self) -> str:
        label = repr(self.original_name) if self.original_name.strip() else "blank header"
        if self.new_name is None:
            return f"Column {self.position} · Dropped {label}. Values match source column {self.identical_to}."
        return f"Column {self.position} · Renamed {label} to {self.new_name!r}."


@dataclass(frozen=True)
class CleanedCsv:
    source: Path
    data: pd.DataFrame
    changes: tuple[HeaderChange, ...]

    def save(self, path: Path) -> None:
        if path.suffix.lower() != ".csv":
            raise ValueError("Choose a name ending in .csv.")
        if path.resolve() == self.source.resolve() or (
            path.exists() and self.source.exists() and path.samefile(self.source)
        ):
            raise ValueError("Choose a different filename from the source CSV.")
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                self.data.to_csv(stream, index=False, lineterminator="\r\n")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class HeaderRepair:
    source: Path
    data: pd.DataFrame
    issues: tuple[HeaderIssue, ...]

    def prepare(self, edits: Mapping[int, str | None]) -> CleanedCsv:
        """Apply positional names or drop explicitly selected, proven-identical copies."""
        by_position = {issue.position: issue for issue in self.issues}
        if edits.keys() - by_position.keys():
            raise ValueError("Choose edits for the columns listed in the repair panel.")
        names, kept, changes = [], [], []
        for position, original in enumerate(self.data.columns, 1):
            name = edits.get(position, original)
            if name is None:
                match = by_position[position].identical_to
                if match is None:
                    raise ValueError(f"Column {position} needs a name. It has no identical copy.")
                changes.append(HeaderChange(position, original, None, match))
            else:
                kept.append(position - 1)
                names.append(name)
                if name != original:
                    changes.append(HeaderChange(position, original, name))
        _validate_header(names)
        cleaned = self.data.iloc[:, kept].set_axis(names, axis="columns")
        return CleanedCsv(self.source, cleaned, tuple(changes))


def read_csv_for_inspection(file_path: Path) -> pd.DataFrame | HeaderRepair:
    """Allow the desktop to repair headers after validating the CSV records."""
    data = _read_csv(file_path, "utf-8-sig", ",", require_valid_header=False)
    duplicates = data.columns.duplicated(keep=False)
    if not duplicates.any() and all(name.strip() for name in data.columns):
        return data

    used = set(data.columns)
    seen = {}
    issues = []
    for position, (name, duplicate) in enumerate(zip(data.columns, duplicates, strict=True), 1):
        if not name.strip():
            stem = f"column_{position}"
            suggestion = _available_name(stem, used)
            match = None
        elif duplicate:
            copies = seen.setdefault(name, [])
            suggestion = _available_name(name, used) if copies else name
            match = next((other for other in copies if data.iloc[:, position - 1].equals(data.iloc[:, other - 1])), None)
            if match is None:
                copies.append(position)
        else:
            continue
        issues.append(HeaderIssue(position, name, suggestion, match))
    return HeaderRepair(file_path, data, tuple(issues))


def _available_name(stem: str, used: set[str]) -> str:
    name, suffix = stem, 2
    while name in used:
        name = f"{stem}_{suffix}"
        suffix += 1
    used.add(name)
    return name


@dataclass
class DatasetProfile:
    row_count: int
    column_count: int
    columns: pd.DataFrame  # One row per original column, in source order.
    preview: pd.DataFrame


def profile_dataset(df: pd.DataFrame, policy: MissingDataPolicy | None = None) -> DatasetProfile:
    """Describe original values, interpreting missing tokens only for the statistics."""
    mask = missing_mask(df, policy or MissingDataPolicy())
    summaries = []
    for column in df:
        series = df[column]
        missing = mask[column]
        present = series[~missing]
        numeric = pd.to_numeric(present, errors="coerce")
        has_code = present.astype(str).str.match(r"^[+-]?0\d").any()
        kind = "empty" if present.empty else "categorical"
        if len(present) and numeric.notna().all() and not has_code:
            kind = "numeric"
        summaries.append({
            "column": column, "inferred_type": kind,
            "missing_count": int(missing.sum()), "missing_fraction": float(missing.mean()),
            "missing_tokens": series[missing & series.notna()].value_counts().to_dict(),
            "distinct_count": int(present.nunique()),
            "frequencies": present.value_counts().to_dict() if kind == "categorical" else {},
        })
    return DatasetProfile(len(df), len(df.columns), pd.DataFrame(summaries), df.head(5).copy())
