from operator import ge, gt, le, lt

import pandas as pd



_SCORE_COMPARISONS = {"<": lt, "<=": le, ">": gt, ">=": ge}


def predictions_at_cutoff(
    scores: pd.Series,
    cutoff: float,
    score_operator: str,
) -> pd.Series:
    """Convert validated numeric scores to binary labels on the original scale."""
    comparison = _SCORE_COMPARISONS.get(score_operator)
    if comparison is None:
        raise ValueError("Use one of <, <=, >, or >= for a score cutoff.")
    if scores.isna().any():
        raise ValueError("Cannot apply a cutoff to missing scores.")

    return comparison(scores, cutoff).astype(int)