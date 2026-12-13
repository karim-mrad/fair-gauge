"""Budgeted probability-scale Shapley estimation with an empirical background."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import comb, isfinite, isclose
from numbers import Integral, Real

import numpy as np
import pandas as pd

# Calibrated with Phase 3 profiles of numeric and one-hot pipelines and three
# classifier families. The actual estimator can allocate its own workspace.
_SCORING_BATCH_ROWS = 1024
_ORDER_BATCH_PAIRS = 16
_PROBABILITY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class AttributionLimits:
    """Per-case limits for probability attributions, in rows, work units and bytes."""

    max_exact_subsets: int = 1024
    # Ten-feature Bank checks need about 1.3 million units with the sampled backgrounds.
    max_exact_work: int = 1_500_000
    max_score_evaluations: int = 32_768
    max_working_bytes: int = 16 * 1024**2
    max_permutations: int = 1024
    mc_half_width: float = .01
    checkpoint_change: float = .005

    def __post_init__(self) -> None:
        integers = {
            "max_exact_subsets": (self.max_exact_subsets, 0),
            "max_exact_work": (self.max_exact_work, 0),
            "max_score_evaluations": (self.max_score_evaluations, 2),
            "max_working_bytes": (self.max_working_bytes, 1),
            "max_permutations": (self.max_permutations, 2),
        }
        for name, (value, minimum) in integers.items():
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
            object.__setattr__(self, name, int(value))
        if self.max_permutations % 2:
            raise ValueError("max_permutations must allow complete forward and reverse pairs.")
        for name in ("mc_half_width", "checkpoint_change"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be a number greater than zero and at most one.")
            object.__setattr__(self, name, float(value))


class AttributionBudgetError(ValueError):
    """The selected budget cannot support complete attribution paths."""


@dataclass(frozen=True)
class _ScoreShape:
    original: int
    fitted: int
    tree_work: int

    @property
    def work_per_row(self) -> int:
        return self.original + self.fitted + self.tree_work

    @property
    def estimated_score_row_bytes(self) -> int:
        return 192 + 32 * self.original + 16 * self.fitted

    @property
    def mask_bytes(self) -> int:
        return (self.original + 7) // 8

    @property
    def estimated_mask_bytes(self) -> int:
        return 224 + self.mask_bytes


class _CoalitionScores:
    """Score batches of unique subsets with bounded storage for reusable masks."""

    def __init__(self, inputs: pd.DataFrame, predict: Callable, shape: _ScoreShape, limits: AttributionLimits):
        self.inputs = inputs
        self.background_rows = len(inputs) - 1
        self.predict = predict
        self.shape = shape
        self.limits = limits
        self.columns = [inputs[name].array for name in inputs]
        self.evaluations = 0
        self.peak_batch_rows = 0
        self.fixed: dict[int, float] = {}
        self.cache: OrderedDict[int, float] = OrderedDict()
        self.max_cached = min(2048, (limits.max_working_bytes // 8) // shape.estimated_mask_bytes)
        self.batch_rows = min(_SCORING_BATCH_ROWS, (limits.max_working_bytes // 2) // shape.estimated_score_row_bytes)
        self.batch_masks = self.batch_rows // self.background_rows
        if self.batch_masks < 1:
            raise AttributionBudgetError("The workspace limit cannot hold one coalition for this background sample.")

    @property
    def remaining(self) -> int:
        return (self.limits.max_score_evaluations - self.evaluations) // self.background_rows

    @property
    def integer_type(self):
        return np.uint64 if self.shape.original <= 64 else object

    def _predict_batch(self, masks: list[int]) -> np.ndarray:
        size = self.background_rows
        background_positions = np.arange(size, dtype=np.intp)
        if self.shape.original <= 64:
            integers = np.asarray(masks, dtype=np.uint64)
            membership = (((integers >> j) & 1).astype(np.intp) for j in range(self.shape.original))
        else:
            encoded = b"".join(mask.to_bytes(self.shape.mask_bytes, "little") for mask in masks)
            packed = np.frombuffer(encoded, dtype=np.uint8).reshape(len(masks), self.shape.mask_bytes)
            membership = (((packed[:, j // 8] >> (j % 8)) & 1).astype(np.intp) for j in range(self.shape.original))
        hybrids = pd.DataFrame({
            name: column.take(np.where(indices[:, None], size, background_positions).ravel())
            for name, column, indices in zip(self.inputs.columns, self.columns, membership, strict=True)
        }, copy=False)
        return self.predict(hybrids).reshape(len(masks), size).mean(axis=1)

    def scores(self, masks: np.ndarray, *, remember: bool = True) -> np.ndarray:
        values = np.empty(len(masks))
        pending = []
        for i, raw in enumerate(masks):
            mask = int(raw)
            if mask in self.fixed:
                values[i] = self.fixed[mask]
            elif mask in self.cache:
                values[i] = self.cache[mask]
                self.cache.move_to_end(mask)
            else:
                pending.append((i, mask))
        if len(pending) > self.remaining:
            raise AttributionBudgetError("The model evaluation limit cannot score another batch of complete paths.")

        for start in range(0, len(pending), self.batch_masks):
            positions, keys = zip(*pending[start:start + self.batch_masks], strict=True)
            estimates = self._predict_batch(list(keys))
            rows = len(keys) * self.background_rows
            self.evaluations += rows
            self.peak_batch_rows = max(self.peak_batch_rows, rows)
            values[list(positions)] = estimates
            if remember and self.max_cached:
                for mask, estimate in zip(keys, estimates, strict=True):
                    self.cache[mask] = float(estimate)
                    if len(self.cache) > self.max_cached:
                        self.cache.popitem(last=False)
        return values


def _check_endpoints(values: np.ndarray, baseline: float, probability: float) -> None:
    if not (isclose(values[0], baseline, rel_tol=0, abs_tol=_PROBABILITY_TOLERANCE)
            and isclose(values[-1], probability, rel_tol=0, abs_tol=_PROBABILITY_TOLERANCE)):
        raise ValueError("The attribution endpoints did not reproduce the fitted scores.")


def _exact_subset_count(shape: _ScoreShape, limits: AttributionLimits, background_rows: int) -> int | None:
    budget = min(limits.max_exact_subsets, limits.max_score_evaluations // background_rows,
                 limits.max_exact_work // (shape.work_per_row * background_rows),
                 (limits.max_working_bytes // 4) // shape.estimated_mask_bytes)
    # Compare the budget's bit length before forming any exponential table.
    return 1 << shape.original if shape.original < min(budget.bit_length(), 63) else None


def _exact(scorer: _CoalitionScores, subset_count: int, baseline: float, probability: float) -> np.ndarray:
    size = scorer.shape.original
    masks = np.arange(subset_count, dtype=np.intp)
    values = scorer.scores(masks, remember=False)
    _check_endpoints(values, baseline, probability)
    by_size = np.array([1 / (size * comb(size - 1, n)) for n in range(size)])
    weights = by_size[np.fromiter((int(mask).bit_count() for mask in masks[:-1]), dtype=np.intp)]
    terms = np.empty(size)
    for feature in range(size):
        bit = 1 << feature
        absent = masks[(masks & bit) == 0]
        terms[feature] = np.dot(weights[absent], values[absent | bit] - values[absent])
    return terms


def _pair_samples(scorer: _CoalitionScores, forwards: np.ndarray) -> np.ndarray:
    order_count = 2 * len(forwards)
    size = scorer.shape.original
    orders = np.stack((forwards, forwards[:, ::-1]), axis=1).reshape(order_count, size)
    weights = np.left_shift(1, orders.astype(scorer.integer_type))
    paths = np.zeros((order_count, size + 1), dtype=scorer.integer_type)
    np.cumsum(weights, axis=1, out=paths[:, 1:])
    masks, inverse = np.unique(paths, return_inverse=True)
    probabilities = scorer.scores(masks)[inverse].reshape(paths.shape)
    contributions = np.empty_like(orders, dtype=float)
    np.put_along_axis(contributions, orders, np.diff(probabilities, axis=1), axis=1)
    return contributions.reshape(len(forwards), 2, size).mean(axis=1)


def _approximate(scorer: _CoalitionScores, baseline: float, probability: float) -> tuple[np.ndarray, dict]:
    shape, limits = scorer.shape, scorer.limits
    order_bytes = 2 * (shape.original + 1) * (shape.estimated_mask_bytes + 64)
    pair_capacity = min(_ORDER_BATCH_PAIRS, (limits.max_working_bytes // 4) // order_bytes)
    if not pair_capacity:
        raise AttributionBudgetError("The workspace limit cannot hold one complete forward and reverse pair.")

    full = (1 << shape.original) - 1
    endpoints = scorer.scores(np.array([0, full], dtype=scorer.integer_type), remember=False)
    _check_endpoints(endpoints, baseline, probability)
    scorer.fixed = {0: float(endpoints[0]), full: float(endpoints[1])}
    rng = np.random.default_rng(42)
    total = np.zeros(shape.original)
    squares = np.zeros(shape.original)
    seen = 0
    previous = None
    confirmations = 0
    width = shift = None
    effects = total
    checkpoint = 16
    max_pairs = limits.max_permutations // 2
    stop = "permutation_limit"

    while seen < max_pairs:
        # Endpoints are pinned. Two paths have at most this many new masks.
        interior_bound = 2 * (shape.original - 1)
        available_pairs = scorer.remaining // interior_bound if interior_bound else max_pairs
        count = min(pair_capacity, max_pairs - seen, max(checkpoint - seen, 1), available_pairs)
        if not count:
            stop = "score_evaluation_limit"
            break
        forwards = np.array([rng.permutation(shape.original) for _ in range(count)])
        pairs = _pair_samples(scorer, forwards)
        total += pairs.sum(axis=0)
        squares += np.square(pairs).sum(axis=0)
        seen += count
        effects = total / seen
        if seen == checkpoint:
            variance = np.maximum(0., (squares - total * effects) / (seen - 1))
            width = float(np.max(1.96 * np.sqrt(variance / seen)))
            shift = None if previous is None else float(np.max(np.abs(effects - previous)))
            stable = shift is not None and width <= limits.mc_half_width and shift <= limits.checkpoint_change
            confirmations = confirmations + 1 if stable else 0
            if confirmations == 2:
                stop = "convergence_targets_met"
                break
            previous = effects
            checkpoint *= 2

    if seen == 0:
        raise AttributionBudgetError("The evaluation limit cannot score one complete forward and reverse pair.")
    # A budget can end between the configured checkpoints.
    if seen > 1:
        variance = np.maximum(0., (squares - total * effects) / (seen - 1))
        width = float(np.max(1.96 * np.sqrt(variance / seen)))
    return effects, {
        "status": "converged" if stop == "convergence_targets_met" else "unconverged",
        "stop_reason": stop,
        "permutations": 2 * seen,
        "independent_pairs": seen,
        "max_heuristic_mc_half_width": width,
        "last_checkpoint_change": shift,
        "consecutive_stable_checkpoints": confirmations,
    }


def probability_effects(
    inputs: pd.DataFrame, predict: Callable, *, baseline: float, probability: float,
    fitted_width: int, tree_work: int, limits: AttributionLimits,
) -> tuple[np.ndarray, dict, dict]:
    """Estimate contributions with background rows followed by the case to explain."""
    if len(inputs) < 2:
        raise ValueError("Provide at least one background row and one case to explain.")
    shape = _ScoreShape(len(inputs.columns), fitted_width, tree_work)
    # The temporary vectors scale with original width, even if scoring is sparse.
    if shape.original * 128 > limits.max_working_bytes // 4:
        raise AttributionBudgetError("The workspace limit cannot hold the attribution vectors for this input width.")
    solver = _CoalitionScores(inputs, predict, shape, limits)
    subsets = _exact_subset_count(shape, limits, solver.background_rows)
    if subsets is not None:
        effects = _exact(solver, subsets, baseline, probability)
        diagnostic = {
            "status": "exact",
            "stop_reason": "all_subsets_scored",
            "permutations": 0,
            "independent_pairs": 0,
            "max_heuristic_mc_half_width": None,
            "last_checkpoint_change": None,
        }
    else:
        effects, diagnostic = _approximate(solver, baseline, probability)
    budget = {
        "original_features": shape.original,
        "fitted_features": shape.fitted,
        "estimated_work_per_scored_row": shape.work_per_row,
        "exact_subsets": subsets,
        "background_rows": solver.background_rows,
        "scored_rows": solver.evaluations,
        "largest_scoring_batch_rows": solver.peak_batch_rows,
        "limits": asdict(limits),
    }
    return effects, budget, diagnostic
