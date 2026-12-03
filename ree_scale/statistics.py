"""Regression scores, paired split intervals, and test sampling sensitivity."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

METRICS = ("r2", "mae", "rmse")


def _r2(
    squared_error: np.ndarray, target_ss: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    ratio = np.divide(
        squared_error, target_ss, out=np.zeros_like(squared_error), where=target_ss > 0
    )
    finite_r2 = np.where(target_ss > 0, 1 - ratio, (squared_error == 0).astype(float))
    return np.where(counts >= 2, finite_r2, np.nan)


def metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R², mean absolute error and root mean squared error."""
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if truth.ndim != 1 or truth.shape != prediction.shape or len(truth) == 0:
        raise ValueError("Expected equal-length nonempty vectors of targets and predictions")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Targets and predictions must be finite")
    error = prediction - truth
    squared_error = error @ error
    centered = truth - truth.mean()
    return {
        "r2": float(_r2(squared_error, centered @ centered, len(truth))),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(squared_error / len(truth))),
    }


def _normal_interval(mean: float, sd: float | None, n: int) -> dict:
    half_width = 1.96 * sd / np.sqrt(n) if sd is not None else None
    return {
        "mean": mean,
        "sd": sd,
        "lower": float(mean - half_width) if half_width is not None else None,
        "upper": float(mean + half_width) if half_width is not None else None,
        "n": n,
    }


def mean_interval(values: Iterable[float]) -> dict:
    """Estimate the mean with an approximate 95% interval across random splits."""
    sample = np.asarray(list(values), dtype=float)
    if sample.ndim != 1:
        raise ValueError("Expected a vector of split estimates")
    sample = sample[np.isfinite(sample)]
    if len(sample) == 0:
        return {"mean": None, "sd": None, "lower": None, "upper": None, "n": 0}
    sd = float(sample.std(ddof=1)) if len(sample) > 1 else None
    return _normal_interval(float(sample.mean()), sd, len(sample))


def paired_gain(start: Iterable[float], end: Iterable[float], *, scale: float = 1.0) -> dict:
    """Estimate a seed-paired end-minus-start gain, with optional rescaling."""
    start, end = _paired_samples(start, end)
    return mean_interval((end - start) * scale)


def _paired_samples(start: Iterable[float], end: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    start = np.asarray(list(start), dtype=float)
    end = np.asarray(list(end), dtype=float)
    if start.ndim != 1 or start.shape != end.shape or len(start) == 0:
        raise ValueError("Expected matching beginning and ending split estimates")
    valid = np.isfinite(start) & np.isfinite(end)
    return start[valid], end[valid]


def relative_mae_reduction(start: Iterable[float], end: Iterable[float]) -> dict:
    """Report 100 × (1 − mean(end)/mean(start)) with a paired delta interval."""
    start, end = _paired_samples(start, end)
    if not len(start) or start.mean() <= 0:
        return {"mean": None, "sd": None, "lower": None, "upper": None, "n": len(start)}
    baseline, endpoint = start.mean(), end.mean()
    reduction = float(100 * (1 - endpoint / baseline))
    # Each influence combines both estimates from the same seed.
    influence = 100 * (-(end - endpoint) / baseline + endpoint * (start - baseline) / baseline**2)
    sd = float(influence.std(ddof=1)) if len(start) > 1 else None
    return _normal_interval(reduction, sd, len(start))


def resample_scores(
    y_true: np.ndarray,
    predictions: np.ndarray,
    permutations: np.ndarray,
    counts: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Score test subsets as arrays indexed by resample, train size and metric."""
    truth = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    orders = np.asarray(permutations)
    prefixes = np.stack(list(counts.values()))
    if (
        truth.ndim != 1
        or predictions.ndim != 2
        or predictions.shape[1] != len(truth)
        or orders.ndim != 2
        or orders.shape[1] != len(truth)
        or len(orders) == 0
        or not np.issubdtype(orders.dtype, np.integer)
        or np.any(orders < 0)
        or np.any(orders >= len(truth))
        or prefixes.shape != (len(counts), len(predictions))
        or not np.issubdtype(prefixes.dtype, np.integer)
        or np.any(prefixes < 1)
        or np.any(prefixes > len(truth))
        or not np.isfinite(truth).all()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Test-size counts, predictions, targets and permutations must align")

    n_protocols, n_train_sizes = prefixes.shape
    score = np.empty((len(orders), n_protocols, n_train_sizes, len(METRICS)))
    train_positions = np.arange(n_train_sizes)
    endpoint = prefixes - 1
    full = np.array([tuple(metric_row(truth, p).values()) for p in predictions])
    is_full = prefixes == len(truth)
    centered = truth - truth.mean()

    for repeat, order in enumerate(orders):
        error = predictions[:, order] - truth[order]
        cumulative_squared = np.cumsum(error**2, axis=1)[train_positions, endpoint]
        cumulative_absolute = np.cumsum(np.abs(error), axis=1)[train_positions, endpoint]
        sampled = centered[order]
        sums = np.cumsum(sampled)[endpoint]
        sum_squares = np.cumsum(sampled**2)[endpoint]
        target_ss = sum_squares - sums**2 / prefixes
        score[repeat, ..., 0] = _r2(cumulative_squared, target_ss, prefixes)
        score[repeat, ..., 1] = cumulative_absolute / prefixes
        score[repeat, ..., 2] = np.sqrt(cumulative_squared / prefixes)
        where_full = np.where(is_full)
        score[repeat][where_full] = full[where_full[1]]

    return {protocol: score[:, i] for i, protocol in enumerate(counts)}


def _average_resamples(seed_scores: Iterable[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    by_seed = list(seed_scores)
    if not by_seed:
        raise ValueError("Expected at least one split of resample scores")
    protocols = by_seed[0].keys()
    if any(protocols != scores.keys() for scores in by_seed):
        raise ValueError("Test protocols must agree across splits")
    return {
        protocol: np.mean([scores[protocol] for scores in by_seed], axis=0)
        for protocol in protocols
    }


def resample_summary(
    seed_scores: Iterable[Mapping[str, np.ndarray]],
) -> dict[str, dict[str, np.ndarray]]:
    """Average splits within each repeat, then summarize the conditional resample distribution."""
    return {
        protocol: {
            "mean": scores.mean(axis=0),
            "lower": np.quantile(scores, 0.025, axis=0),
            "upper": np.quantile(scores, 0.975, axis=0),
        }
        for protocol, scores in _average_resamples(seed_scores).items()
    }


def _breakpoint_fit(sizes: np.ndarray, curves: np.ndarray) -> dict[str, np.ndarray]:
    """Fit continuous broken lines with at least three grid points on each side."""
    x = sizes / 1000.0
    knots = np.arange(2, len(sizes) - 2)
    design_line = np.column_stack((np.ones_like(x), x))
    line_coef = np.linalg.lstsq(design_line, curves.T, rcond=None)[0]
    line_error = ((curves.T - design_line @ line_coef) ** 2).sum(axis=0)
    errors, coefficients = [], []
    for knot in knots:
        design = np.column_stack((design_line, np.maximum(0, x - x[knot])))
        coef = np.linalg.lstsq(design, curves.T, rcond=None)[0]
        errors.append(((curves.T - design @ coef) ** 2).sum(axis=0))
        coefficients.append(coef)
    errors = np.stack(errors)
    samples = np.arange(curves.shape[0])
    best = errors.argmin(axis=0)
    slopes = np.asarray(coefficients)[best, :, samples]
    return {
        "knot": sizes[knots[best]],
        "slope_before": slopes[:, 1],
        "slope_after": slopes[:, 1] + slopes[:, 2],
        "sse_improvement": 1 - errors[best, samples] / np.maximum(line_error, 1e-20),
        "boundary_knot": (best == 0) | (best == len(knots) - 1),
    }


def stage_sensitivity(
    seed_scores: Iterable[Mapping[str, np.ndarray]],
    train_sizes: Sequence[int],
    *,
    boundary: int = 3000,
) -> dict[str, dict]:
    """Summarize early-minus-late gain and descriptive breakpoint uncertainty."""
    sizes = np.asarray(train_sizes)
    if sizes.ndim != 1 or len(sizes) < 5 or np.any(np.diff(sizes) <= 0):
        raise ValueError("Breakpoint fitting needs at least five increasing training sizes")
    split = int(np.argmin(np.abs(sizes[1:-1] - boundary))) + 1
    averaged = _average_resamples(seed_scores)
    full_fit = _breakpoint_fit(sizes, averaged["full"][..., 0])
    summaries = {}
    for protocol, scores in averaged.items():
        r2 = scores[..., 0]
        if not np.isfinite(r2).all():
            continue
        early = (r2[:, split] - r2[:, 0]) * 1000 / (sizes[split] - sizes[0])
        late = (r2[:, -1] - r2[:, split]) * 1000 / (sizes[-1] - sizes[split])
        fit = _breakpoint_fit(sizes, r2)
        knots = fit["knot"]
        summaries[protocol] = {
            "stage_boundary": int(sizes[split]),
            "early_gain_mean": float(early.mean()),
            "late_gain_mean": float(late.mean()),
            "early_minus_late_lower": float(np.quantile(early - late, 0.025)),
            "early_minus_late_upper": float(np.quantile(early - late, 0.975)),
            "fraction_early_gt_late": float(np.mean(early > late)),
            "knot_median": float(np.median(knots)),
            "knot_lower": float(np.quantile(knots, 0.025)),
            "knot_upper": float(np.quantile(knots, 0.975)),
            "median_knot_shift_vs_full": float(np.median(knots - full_fit["knot"])),
            "fraction_slowing": float(np.mean(fit["slope_before"] > fit["slope_after"])),
            "fraction_boundary_knot": float(fit["boundary_knot"].mean()),
            "mean_sse_improvement": float(fit["sse_improvement"].mean()),
        }
    return summaries
