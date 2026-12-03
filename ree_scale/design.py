"""Nested training, paired test sampling, and extractant expansion."""

from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

SEEDS = tuple(range(42, 133, 10))
EXPANSION_SEEDS = SEEDS[:5]
FIXED_TEST_SIZES = (128, 512, 1024)
RESAMPLES = 200
EXPANSION_BUDGET = 3689


def split_full(n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split one permutation into the training pool and the fixed test pool."""
    n_test = round(n_rows * 0.20)
    if n_test < 2 or n_rows - n_test < 3:
        raise ValueError("At least two test rows and three training rows are required")
    order = np.random.RandomState(seed).permutation(n_rows)
    return order[n_test:], order[:n_test]


def percent_sizes(max_train: int, steps: int = 20) -> list[int]:
    """Give distinct nested prefix sizes from 1/steps to the full pool."""
    if max_train < 1 or steps < 1:
        raise ValueError("Pool size and the number of steps must be positive")
    sizes = (max(1, round((step / steps) * max_train)) for step in range(1, steps + 1))
    return list(dict.fromkeys(sizes))


def test_permutations(n_test: int, seed: int, repeats: int = RESAMPLES) -> np.ndarray:
    """Return positions within the fixed test pool, shared by every model and size."""
    if n_test < 2 or repeats < 1:
        raise ValueError("Need at least two test rows and one test resample")
    rng = np.random.default_rng(20261103 + seed * 1009)
    return np.stack([rng.permutation(n_test) for _ in range(repeats)])


def test_counts(
    train_sizes: Sequence[int], n_test: int, fixed_sizes: Sequence[int] = FIXED_TEST_SIZES
) -> dict[str, np.ndarray]:
    """Define prefix lengths for complete, fixed-size, and dynamic evaluation."""
    if n_test < 2 or any(not 2 <= count <= n_test for count in fixed_sizes):
        raise ValueError("Each fixed test size must be between 2 and the test pool size")
    sizes = np.asarray(train_sizes, dtype=int)
    if sizes.ndim != 1 or len(sizes) == 0 or np.any(sizes < 1):
        raise ValueError("Training sizes must be a nonempty sequence of positive counts")
    return {
        "full": np.full_like(sizes, n_test),
        **{f"fixed_{n}": np.full_like(sizes, n) for n in fixed_sizes},
        "dynamic": np.clip(sizes // 4, 1, n_test),
    }


def _lineage_keys(
    conditions: pd.DataFrame,
    y: np.ndarray,
    extractants: np.ndarray,
    condition_columns: Sequence[str],
) -> Iterator[tuple]:
    chemistry = np.asarray(extractants, dtype=str)
    values = conditions.loc[:, list(condition_columns)].to_numpy(dtype=float)
    numeric = np.column_stack((values, np.asarray(y, dtype=float)))
    if chemistry.shape != (len(numeric),) or not np.isfinite(numeric).all():
        raise ValueError("Provide aligned extractants and finite conditions and targets")
    return ((smiles, *row) for smiles, row in zip(chemistry, numeric.round(8)))


def establish_lineage(
    X: pd.DataFrame,
    y: np.ndarray,
    extractants: np.ndarray,
    X_baseline: pd.DataFrame,
    y_baseline: np.ndarray,
    extractants_baseline: np.ndarray,
    condition_columns: Sequence[str],
) -> np.ndarray:
    """Match complete baseline records one-to-one in the larger table.

    Keys use the input extractant identifier, condition columns, and target,
    with numeric fields rounded to eight decimals. Pass original condition
    precision so rounding is applied before any modeling dtype conversion.
    """
    available = defaultdict(deque)
    for index, signature in enumerate(_lineage_keys(X, y, extractants, condition_columns)):
        available[signature].append(index)
    matched = []
    for signature in _lineage_keys(X_baseline, y_baseline, extractants_baseline, condition_columns):
        occurrences = available.get(signature)
        if occurrences:
            matched.append(occurrences.popleft())
    if not matched:
        raise ValueError("No baseline records matched the larger table")
    return np.asarray(sorted(matched), dtype=int)


def split_base(base_idx: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the sorted training, validation, and test portions of one baseline split."""
    n_holdout = round(len(base_idx) * 0.20)
    if n_holdout < 2 or len(base_idx) - 2 * n_holdout < 3:
        raise ValueError("Expansion needs at least two rows in each baseline holdout")
    order = np.random.RandomState(seed).permutation(base_idx)
    test = np.sort(order[:n_holdout])
    validation = np.sort(order[n_holdout : n_holdout * 2])
    train = np.sort(order[n_holdout * 2 :])
    return train, validation, test


class ExpansionSplit(NamedTuple):
    route: str
    fraction: float
    n_added: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def expansion_splits(
    extractants: np.ndarray,
    baseline_indices: np.ndarray,
    seed: int,
    *,
    budget: int | None = EXPANSION_BUDGET,
    steps: int = 20,
) -> Iterator[ExpansionSplit]:
    """Use equal, nested budgets from known and new extractant pools."""
    chemistry = np.asarray(extractants, dtype=str)
    baseline = np.asarray(baseline_indices)
    if (
        chemistry.ndim != 1
        or baseline.ndim != 1
        or not np.issubdtype(baseline.dtype, np.integer)
        or len(baseline) != len(np.unique(baseline))
        or np.any(baseline < 0)
        or np.any(baseline >= len(chemistry))
    ):
        raise ValueError("Baseline indices must be unique positions in the extractant list")
    if steps < 1:
        raise ValueError("Expansion needs a positive number of steps")

    baseline = np.sort(baseline)
    train, validation, test = split_base(baseline, seed)
    candidates = np.setdiff1d(np.arange(len(chemistry)), baseline, assume_unique=True)
    known = np.isin(chemistry[candidates], chemistry[baseline])
    pools = {
        "known": np.random.RandomState(seed + 2000).permutation(candidates[known]),
        "new": np.random.RandomState(seed + 3000).permutation(candidates[~known]),
    }
    common_budget = min(map(len, pools.values()))
    if budget is None:
        budget = common_budget
    if not 1 <= budget <= common_budget:
        raise ValueError(f"Expansion needs a positive budget at or below {common_budget}")

    for step in range(steps + 1):
        fraction = step / steps
        n_added = round(budget * fraction)
        for route, pool in pools.items():
            yield ExpansionSplit(
                route, fraction, n_added, np.concatenate((train, pool[:n_added])),
                validation, test,
            )
