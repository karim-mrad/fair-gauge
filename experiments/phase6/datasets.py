"""Load the two official, checksum-pinned UCI archives for Phase 6."""

from dataclasses import dataclass
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from experiments.freeze_compas_baselines import digest


ARCHIVES = {
    "adult": ("https://archive.ics.uci.edu/static/public/2/adult.zip",
              "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"),
    "student": ("https://archive.ics.uci.edu/static/public/320/student+performance.zip",
                "82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177"),
}
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
TARGET = "observed"


@dataclass
class Dataset:
    name: str
    train: pd.DataFrame
    official_test: pd.DataFrame | None
    groups: tuple[str, ...]
    feature_types: dict[str, str]
    source: dict

    def profile(self):
        frames = [self.train] if self.official_test is None else [self.train, self.official_test]
        data = pd.concat(frames, ignore_index=True)
        return {
            **self.source, "source_rows": len(data), "training_source_rows": len(self.train),
            "official_test_rows": len(self.official_test) if self.official_test is not None else None,
            "positive_outcomes": int(data[TARGET].sum()), "positive_fraction": float(data[TARGET].mean()),
            "groups": list(self.groups), "predictors": self.feature_types,
            "missing_predictors": {field: int(data[field].isna().sum()) for field in self.feature_types},
            "source_group_counts": [{**dict(zip(self.groups, key, strict=True)), "rows": int(count)}
                                    for key, count in data.groupby(list(self.groups), observed=True).size().items()],
        }


def archive_path(key, directory, download):
    url, expected = ARCHIVES[key]
    destination = directory / f"{key}.zip"
    if destination.is_file():
        if digest(destination) != expected:
            raise ValueError(f"The cached {key} archive differs from the pinned source.")
        return destination
    if not download:
        raise FileNotFoundError(f"Supply the pinned {key}.zip or run with --download.")
    from hashlib import sha256
    with urlopen(url, timeout=45) as response:
        data = response.read()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"The authoritative {key} archive has changed.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return destination


def _adult(path):
    columns = [
        "age", "workclass", "sampling_weight", "education", "education_num", "marital_status", "occupation",
        "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", TARGET,
    ]
    numeric = {"age", "education_num", "capital_gain", "capital_loss", "hours_per_week"}
    groups = ("race", "sex")
    features = {name: ("numeric" if name in numeric else "categorical") for name in columns
                if name not in (*groups, "sampling_weight", "education", TARGET)}
    data = []
    with ZipFile(path) as archive:
        for filename in ("adult.data", "adult.test"):
            frame = pd.read_csv(BytesIO(archive.read(filename)), header=None, names=columns, skipinitialspace=True,
                                comment="|", na_values="?")
            labels = frame[TARGET].str.strip().str.removesuffix(".")
            if set(labels) != {"<=50K", ">50K"}:
                raise ValueError(f"Unexpected Adult outcome labels at {filename}.")
            frame[TARGET] = (labels == ">50K").astype(int)
            data.append(frame[[*features, *groups, TARGET]])
    if tuple(map(len, data)) != (32561, 16281):
        raise ValueError("Adult split sizes differed from the pinned releases.")
    return Dataset("Adult Census Income", *data, groups, features, {
        "citation": "Becker, B. and Kohavi, R. (1996). Adult. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C5XW20",
        "outcome": "Recorded yearly income exceeds USD 50,000.",
        "preparation": "Original train and test files. Removed the test label suffix and used the numeric education field. "
                       "Omitted census sampling weights and the duplicate education category. Group rates are unweighted.",
    })


def _student(path):
    with ZipFile(path) as outer, ZipFile(BytesIO(outer.read("student.zip"))) as inner:
        raw = pd.read_csv(BytesIO(inner.read("student-por.csv")), sep=";")
    numeric = {"age", "Medu", "Fedu", "traveltime", "studytime", "failures"}
    candidates = ("age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "traveltime",
                  "studytime", "failures", "schoolsup", "famsup", "higher", "internet")
    features = {name: "numeric" if name in numeric else "categorical" for name in candidates}
    groups = ("sex", "school")
    data = raw[[*features, *groups]].assign(observed=(raw.G3 >= 10).astype(int))
    if len(data) != 649 or raw.G3.isna().any():
        raise ValueError("Unexpected Student Performance records.")
    return Dataset("Student Performance (Portuguese)", data, None, groups, features, {
        "citation": "Cortez, P. (2008). Student Performance. UCI Machine Learning Repository.",
        "doi": "https://doi.org/10.24432/C5TG7T",
        "outcome": "Final Portuguese course grade is at least 10 on the recorded 0–20 scale.",
        "preparation": "Portuguese file only. Excluded interim grades G1/G2, absences and the other course. "
                       "School is an audit stratifier. The illustrative split uses the desktop training workflow.",
    })


def load_dataset(key, directory, download):
    path = archive_path(key, directory, download)
    data = (_adult if key == "adult" else _student)(path)
    data.source.update({"archive_url": ARCHIVES[key][0], "sha256": ARCHIVES[key][1], "license": LICENSE})
    return data
