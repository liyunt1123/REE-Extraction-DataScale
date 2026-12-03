"""Grouped KernelSHAP, native TreeSHAP, and repeated-run stability."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import rankdata

FINGERPRINT_UNIT = "ECFP4 (all 2,048 bits)"
TREE_MODELS = ("XGBoost", "CatBoost")


def _kernel_masks(
    n_players: int, rng: np.random.RandomState, n_coalitions: int
) -> tuple[np.ndarray, np.ndarray]:
    # Each size gets its kernel mass, combined with its complementary size.
    sizes = np.arange(1, n_players // 2 + 1)
    paired_sizes = (n_players - 1) // 2
    size_weights = (n_players - 1.0) / (sizes * (n_players - sizes))
    size_weights[:paired_sizes] *= 2.0
    size_weights /= size_weights.sum()

    # Always enumerate singletons and their complements, once per mask.
    singleton_masks = np.eye(n_players)
    if n_players == 2:
        return singleton_masks, np.repeat(0.5, 2)
    fixed = np.empty((2 * n_players, n_players))
    fixed[::2] = singleton_masks
    fixed[1::2] = 1.0 - singleton_masks
    fixed_weights = np.repeat(size_weights[0] / len(fixed), len(fixed))

    if n_coalitions == 0 or n_players == 3:
        return fixed, fixed_weights
    available = (1 << n_players) - 2 - len(fixed)
    if available <= n_coalitions:
        # Small feature spaces may exhaust all subsets before the draw budget.
        extra_masks = []
        extra_weights = []
        for size in range(2, n_players - 1):
            weight = (n_players - 1.0) / (comb(n_players, size) * size * (n_players - size))
            for selected in combinations(range(n_players), size):
                mask = np.zeros(n_players)
                mask[list(selected)] = 1.0
                extra_masks.append(mask)
                extra_weights.append(weight)
        extra_weights = np.asarray(extra_weights)
        extra_weights *= size_weights[1:].sum() / extra_weights.sum()
        return np.vstack([fixed, extra_masks]), np.concatenate([fixed_weights, extra_weights])

    draw_weights = size_weights.copy()
    draw_weights[:paired_sizes] /= 2.0
    draw_weights = draw_weights[1:]
    draw_weights /= draw_weights.sum()
    draws = rng.choice(len(draw_weights), size=4 * n_coalitions, p=draw_weights)

    sampled = []
    seen = set()
    for draw in draws:
        size = int(draw) + 2
        selected = rng.permutation(n_players)[:size]
        mask = np.zeros(n_players)
        mask[selected] = 1.0
        key = mask.tobytes()
        if key in seen:
            continue
        sampled.append(mask)
        seen.add(key)
        if len(sampled) < n_coalitions and size <= paired_sizes:
            complement = 1.0 - mask
            complement_key = complement.tobytes()
            if complement_key not in seen:
                sampled.append(complement)
                seen.add(complement_key)
        if len(sampled) >= n_coalitions:
            break
    if len(sampled) < max(1, n_coalitions // 2):
        raise RuntimeError("KernelSHAP drew too few distinct coalitions.")
    sampled_weights = np.repeat(size_weights[1:].sum() / len(sampled), len(sampled))
    return np.vstack([fixed, sampled]), np.concatenate([fixed_weights, sampled_weights])


def grouped_kernelshap(
    model,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    groups: Mapping[str, list[str]],
    *,
    seed: int,
    n_coalitions: int = 200,
) -> dict[str, float]:
    """Return mean absolute attributions per unit using the supplied background rows."""
    if X_background.empty or X_explain.empty:
        raise ValueError("KernelSHAP requires background and explanation rows.")
    if not X_background.columns.equals(X_explain.columns) or not X_explain.columns.is_unique:
        raise ValueError("KernelSHAP inputs must have the same ordered, unique columns.")
    if n_coalitions < 0:
        raise ValueError("n_coalitions must be nonnegative.")

    # Preserve the original feature order and append the combined fingerprint unit.
    columns = X_explain.columns
    fingerprint = set(groups["fingerprint"])
    if not fingerprint.issubset(columns) or FINGERPRINT_UNIT in columns:
        raise ValueError("The fingerprint group must contain valid feature columns.")
    units = [column for column in columns if column not in fingerprint]
    if fingerprint:
        units.append(FINGERPRINT_UNIT)
    unit_index = {unit: index for index, unit in enumerate(units)}
    feature_units = [unit_index[FINGERPRINT_UNIT if col in fingerprint else col] for col in columns]
    background = X_background.to_numpy(dtype=float)
    explain = X_explain.to_numpy(dtype=float)
    named_columns = getattr(model, "feature_names_in_", None)

    def predict(values: np.ndarray) -> np.ndarray:
        inputs = pd.DataFrame(values, columns=columns) if named_columns is not None else values
        predictions = np.asarray(model.predict(inputs), dtype=float).reshape(-1)
        if len(predictions) != len(values) or not np.all(np.isfinite(predictions)):
            raise ValueError("KernelSHAP requires one finite model prediction per row.")
        return predictions

    baseline = predict(background).mean()
    prediction_gaps = predict(explain) - baseline
    if len(units) == 1:
        return {units[0]: float(np.abs(prediction_gaps).mean())}

    masks, weights = _kernel_masks(len(units), np.random.RandomState(seed + 23), n_coalitions)
    last_unit = masks[:, -1]
    design = masks[:, :-1] - last_unit[:, None]
    weighted = design.T * weights
    try:
        projection = np.linalg.solve(weighted @ design, weighted)
    except np.linalg.LinAlgError:
        scale = np.sqrt(weights)
        projection = np.linalg.pinv(scale[:, None] * design) * scale

    feature_masks = masks[:, feature_units].astype(bool)
    # Bound the size of each temporary batch of masked background rows.
    batch_size = max(1, (32 * 1024**2) // background.nbytes)
    importance = np.zeros(len(units), dtype=float)
    for row, gap in zip(explain, prediction_gaps):
        coalition_predictions = np.empty(len(masks))
        for start in range(0, len(masks), batch_size):
            stop = min(start + batch_size, len(masks))
            masked = np.where(feature_masks[start:stop, None, :], row, background)
            predictions = predict(masked.reshape(-1, explain.shape[1]))
            coalition_predictions[start:stop] = predictions.reshape(-1, len(background)).mean(axis=1)
        fit_target = coalition_predictions - baseline - last_unit * gap
        coefficients = projection @ fit_target
        contributions = np.append(coefficients, gap - coefficients.sum())
        contributions[np.abs(contributions) < 1e-10] = 0.0
        importance += np.abs(contributions)
    return dict(zip(units, (importance / len(explain)).tolist()))


def treeshap(model_name: str, model, X_explain: pd.DataFrame) -> dict[str, float]:
    """Return native tree attributions, summing mean absolute fingerprint-bit values."""
    if X_explain.empty or not X_explain.columns.is_unique:
        raise ValueError("TreeSHAP requires explanation rows and unique feature columns.")
    matrix = X_explain.to_numpy()
    if model_name.casefold() == "xgboost":
        from xgboost import DMatrix

        booster = model.get_booster()
        features = X_explain if booster.feature_names is not None else matrix
        contributions = booster.predict(DMatrix(features), pred_contribs=True)
    elif model_name.casefold() == "catboost":
        from catboost import Pool

        contributions = model.get_feature_importance(Pool(matrix), type="ShapValues")
    else:
        raise ValueError("TreeSHAP is available for XGBoost and CatBoost.")

    # Both native APIs append a baseline column after the feature contributions.
    contributions = np.asarray(contributions, dtype=float)
    if contributions.shape != (len(X_explain), X_explain.shape[1] + 1):
        raise ValueError("TreeSHAP returned an unexpected contribution shape.")
    importance_by_column = np.abs(contributions[:, :-1]).mean(axis=0)
    importance = {}
    for column, value in zip(X_explain.columns, importance_by_column):
        unit = FINGERPRINT_UNIT if column.startswith("ECFP4_") else column
        importance[unit] = importance.get(unit, 0.0) + float(value)
    return importance


def category_shares(
    importance: Mapping[str, float], groups: Mapping[str, list[str]]
) -> dict[str, float]:
    """Normalize per-unit mean absolute attributions and sum them by input group."""
    total = sum(importance.values())
    magnitudes = {
        "conditions": sum(importance[name] for name in groups["conditions"]),
        "descriptors": sum(importance[name] for name in groups["descriptors"]),
        "fingerprint": importance[FINGERPRINT_UNIT] if groups["fingerprint"] else 0.0,
    }
    return {name: value / total if total else 0.0 for name, value in magnitudes.items()}


def stability(
    runs: Mapping[object, Mapping[str, float]] | Iterable[Mapping[str, float]],
    *,
    top_k: int = 10,
) -> dict[str, float | int]:
    """Summarize across run pairs with average rank ties and alphabetical top-k ties."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    run_values = list(runs.values() if isinstance(runs, Mapping) else runs)
    names = sorted(run_values[0]) if run_values else []
    if any(set(run) != set(names) for run in run_values):
        raise ValueError("All attribution runs must use the same explanatory units.")
    if not names and run_values:
        raise ValueError("Attribution runs must contain at least one explanatory unit.")
    vectors = np.array([[run[name] for name in names] for run in run_values], dtype=float)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Attribution magnitudes must be finite.")

    top_sets = [set(sorted(names, key=lambda name: (-run[name], name))[:top_k]) for run in run_values]
    ranks = rankdata(vectors, method="average", axis=1) if run_values else np.empty((0, 0))
    centered = ranks - ranks.mean(axis=1, keepdims=True) if run_values else ranks
    rank_norms = np.linalg.norm(centered, axis=1)

    spearman, jaccard = [], []
    for left, right in combinations(range(len(run_values)), 2):
        norm = rank_norms[left] * rank_norms[right]
        if norm > 0:
            correlation = np.dot(centered[left], centered[right]) / norm
            spearman.append(float(np.clip(correlation, -1.0, 1.0)))
        first, second = top_sets[left], top_sets[right]
        jaccard.append(len(first & second) / len(first | second))
    return {
        "n_pairs": len(jaccard),
        "spearman_mean": float(np.mean(spearman)) if spearman else np.nan,
        "spearman_sd": float(np.std(spearman, ddof=1)) if len(spearman) > 1 else np.nan,
        "jaccard_mean": float(np.mean(jaccard)) if jaccard else np.nan,
        "jaccard_sd": float(np.std(jaccard, ddof=1)) if len(jaccard) > 1 else np.nan,
    }
