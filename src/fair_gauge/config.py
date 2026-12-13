from dataclasses import dataclass, field
from numbers import Integral, Real
from math import isfinite
from typing import Literal


GapIntervalMethod = Literal["bootstrap", "bonferroni_clopper_pearson"]
GAP_INTERVAL_METHOD_LABELS: dict[GapIntervalMethod, str] = {
    "bootstrap": "Simultaneous bootstrap",
    "bonferroni_clopper_pearson": "Adjusted exact binomial",
}
OutcomeMapping = Literal["exact", "other_negative", "other_positive"]
OUTCOME_MAPPING_LABELS: dict[OutcomeMapping, str] = {
    "exact": "Exact labels",
    "other_negative": "All others → Negative",
    "other_positive": "All others → Positive",
}


@dataclass
class MissingDataPolicy:
    """Tokens are case-insensitive. A column override replaces the default tokens."""

    tokens: tuple[str, ...] = ("", "na", "n/a", "nan", "null", "?", "-", "--", "missing", "#n/a")
    column_tokens: dict[str, tuple[str, ...]] = field(default_factory=dict)
    drop_columns: list[str] = field(default_factory=list)
    drop_column_above: float | None = None
    row_columns: list[str] = field(default_factory=list)
    drop_row_at_count: int | None = None
    drop_row_at_fraction: float | None = None
    missing_required: str = "error"  # "exclude" records the affected rows and reasons.

    def __post_init__(self):
        for names in (self.row_columns, self.drop_columns):
            if not isinstance(names, (list, tuple)) or any(not isinstance(c, str) or not c.strip() for c in names):
                raise ValueError("Supply column names as a list or tuple of nonblank strings.")
        for tokens in (self.tokens, *self.column_tokens.values()):
            if not isinstance(tokens, (list, tuple)) or any(not isinstance(t, str) for t in tokens):
                raise ValueError("Missing tokens must be a list or tuple of strings.")
        for value in (self.drop_column_above, self.drop_row_at_fraction):
            if value is not None and (isinstance(value, bool) or not isinstance(value, Real)
                                      or not 0 <= value <= 1):
                raise ValueError("Missing fractions must be between 0 and 1.")
        if self.drop_row_at_fraction == 0:
            raise ValueError("The row fraction must be greater than zero.")
        if self.drop_column_above is not None:
            self.drop_column_above = float(self.drop_column_above)
        if self.drop_row_at_fraction is not None:
            self.drop_row_at_fraction = float(self.drop_row_at_fraction)
        if len(set(self.row_columns)) != len(self.row_columns):
            raise ValueError("Row threshold columns must be distinct.")
        count = self.drop_row_at_count
        if count is not None and (type(count) is not int or not 1 <= count <= len(self.row_columns)):
            raise ValueError("Row count must be between 1 and the number of selected row columns.")
        if self.drop_row_at_fraction is not None and (not self.row_columns or count is not None):
            raise ValueError("A row fraction needs selected row columns and no count threshold.")
        if self.missing_required not in ("error", "exclude"):
            raise ValueError("missing_required must be 'error' or 'exclude'.")


@dataclass
class AuditConfig:
    sensitive_columns: list[str] #specifies up to 3 key sensitive features 
    target_column: str | None = None #specifies the column with the true result

    prediction_column: str | None = None #specifies the model prediction labels
    
    #specifies the features columns the model used to generate predictions
    #can be empty if predictions are already supplied
    feature_columns: list[str] = field(
        default_factory=list
    )

    positive_label: object = 1 #specifies which label we count as positive
    confidence_level: float = 0.95

    min_group_size: int = 30 #number under which we trigger a small-group size warning
    min_metric_denominator: int = 10 #number which we trigger warning for few relevant rows
    random_state: int = 42 #randomness seed
    score_column: str | None = None
    missing_data: MissingDataPolicy = field(default_factory=MissingDataPolicy)
    negative_label: object | None = None
    score_cutoff: float | None = None
    score_operator: str | None = None
    score_scale: str = "score"  # "probability" enforces [0, 1]
    sensitive_bins: dict[str, list[float]] = field(default_factory=dict)
    
    gap_interval_method: GapIntervalMethod = "bootstrap"
    # Leave rates with fewer cases than min_metric_denominator out of the overall gaps.
    # The gap over every group is still recorded next to each affected headline.
    exclude_low_support: bool = True
    review_limit_pp: float | None = None
    outcome_mapping: OutcomeMapping = "exact"

    @property
    def outcome_match_label(self) -> object:
        return self.negative_label if self.outcome_mapping == "other_positive" else self.positive_label

    def __post_init__(self):
        if not isinstance(self.outcome_mapping, str) or self.outcome_mapping not in OUTCOME_MAPPING_LABELS:
            raise ValueError("Choose a valid observed outcome mapping rule.")
        if self.outcome_mapping != "exact":
            if not self.target_column:
                raise ValueError("Choose an observed outcome column to use an outcome fallback rule.")
            label = self.outcome_match_label
            if label is None or (isinstance(label, str) and not label):
                field = "negative_label" if self.outcome_mapping == "other_positive" else "positive_label"
                raise ValueError(f"The observed outcome mapping rule requires {field}.")
        limit = self.review_limit_pp
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, Real) or not 0 <= limit <= 100:
                raise ValueError("The fairness review limit must be between 0 and 100 percentage points.")
            self.review_limit_pp = float(limit)
        if not isinstance(self.gap_interval_method, str) or self.gap_interval_method not in GAP_INTERVAL_METHOD_LABELS:
            raise ValueError("Choose simultaneous bootstrap or adjusted exact binomial gap intervals.")
        if not isinstance(self.exclude_low_support, bool):
            raise ValueError("exclude_low_support must be True or False.")
        if self.score_scale not in ("score", "probability"):
            raise ValueError("score_scale must be 'score' or 'probability'.")
        if (self.score_cutoff is None) != (self.score_operator is None):
            raise ValueError("Supply the score cutoff and its operator together.")
        if self.score_cutoff is not None:
            if (not self.score_column or self.score_operator not in ("<", "<=", ">", ">=")
                    or isinstance(self.score_cutoff, bool) or not isinstance(self.score_cutoff, Real)
                    or not isfinite(self.score_cutoff)):
                raise ValueError("A cutoff needs a score column, finite number and valid operator.")
            if self.score_scale == "probability" and not 0 <= self.score_cutoff <= 1:
                raise ValueError("A probability cutoff must be between 0 and 1.")
        for column, edges in self.sensitive_bins.items():
            if (column not in self.sensitive_columns or len(edges) < 2
                    or any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) for x in edges)
                    or any(a >= b for a, b in zip(edges, edges[1:]))):
                raise ValueError(f"Bins for {column!r} need a sensitive column and increasing finite edges.")
        seed = self.random_state
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("random_state must be a nonnegative integer.")
        self.random_state = int(seed)

        #Confidence Level check
        if not 0 < self.confidence_level < 1:
            raise ValueError(
                "confidence_level must be between 0 and 1, exclusive "
                "(for example, use 0.95 for 95%)."
            )
        
        #Sensitive columns count check
        if not 1 <= len(self.sensitive_columns) <= 3:
            raise ValueError("Choose between 1 and 3 sensitive columns.")
        
        #Sensitive columns duplicates check
        if len(set(self.sensitive_columns)) != len(self.sensitive_columns):
            raise ValueError("Each sensitive column must be selected only once.")
        
        #Sensitive columns non blank names check
        for column in self.sensitive_columns:
            if not isinstance(column, str) or not column.strip():
                raise ValueError("Each sensitive column must have a nonblank name.")
        
        roles = {
            "target": self.target_column,
            "prediction": self.prediction_column,
            "score": self.score_column,
        }
        
        assigned_columns = {}
        
        for role, column in roles.items():
            if column is None:
                continue
            if not isinstance(column, str) or not column.strip():
                raise ValueError(f"The {role} column must have a nonblank name.")
            if column in assigned_columns:
                other_role = assigned_columns[column]
                raise ValueError(
                    f"Column {column!r} is assigned to both {other_role} and {role}."
                )

            assigned_columns[column] = role
