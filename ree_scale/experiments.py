"""Fit models and collect numerical results from the supplied feature matrices."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from . import design, interpretation, statistics
from .features import feature_groups
from .models import fit_model, predict_model

METRICS = ("r2", "mae", "rmse")
TREE_MODELS = interpretation.TREE_MODELS
TASKS = ("scale", "sensitivity", "ablation", "expansion", "kernelshap", "treeshap")


def _summarize(frame, keys, names=METRICS):
    rows = []
    for key, block in frame.groupby(list(keys), sort=False):
        for metric in names:
            rows.append({
                **dict(zip(keys, key, strict=True)),
                "metric": metric,
                **statistics.mean_interval(block[metric].to_numpy()),
            })
    return pd.DataFrame(rows)


def _learning_gain(frame):
    rows = []
    for name, block in frame.groupby("model", sort=False):
        r2 = block.pivot(index="seed", columns="n_train", values="r2")
        mae = block.pivot(index="seed", columns="n_train", values="mae")
        sizes = r2.columns
        if len(sizes) < 2:
            continue
        start, end = sizes[0], sizes[-1]
        endpoints = {"model": name, "start_n_train": start, "end_n_train": end}
        rows.append({
            **endpoints, "metric": "overall_r2_gain",
            **statistics.paired_gain(r2[start], r2[end]),
        })
        rows.append({
            **endpoints, "metric": "relative_mae_reduction_percent",
            **statistics.relative_mae_reduction(mae[start].to_numpy(), mae[end].to_numpy()),
        })
        for low, high in zip(sizes[:-1], sizes[1:], strict=True):
            rows.append({
                "model": name, "start_n_train": low, "end_n_train": high,
                "metric": "r2_gain_per_1000",
                **statistics.paired_gain(r2[low], r2[high], scale=1000 / (high - low)),
            })
    return pd.DataFrame(rows)


def _attribution_frames(runs, groups, top_k):
    unit_rows, share_rows, stability_rows = [], [], []
    for (method, model, n_train), scores in runs.items():
        context = {"method": method, "model": model, "n_train": n_train}
        for seed, importance in scores.items():
            total = sum(importance.values())
            unit_rows.extend({
                **context, "seed": seed, "unit": unit, "mean_abs_contribution": value,
                "share": value / total if total else 0.0,
            } for unit, value in importance.items())
            share_rows.extend({
                **context, "seed": seed, "category": category, "share": share,
            } for category, share in interpretation.category_shares(importance, groups).items())
        if len(scores) >= 2:
            stability_rows.append({
                **context, **interpretation.stability(scores, top_k=top_k),
            })
    return {
        "attribution_units": pd.DataFrame(unit_rows),
        "attribution_category_shares": pd.DataFrame(share_rows),
        "attribution_stability": pd.DataFrame(stability_rows),
    }


def _evaluate(model, X_train, y_train, X_test, y_test):
    full_prediction = predict_model(model, X_test)
    ratio_count = min(len(y_test), max(1, (len(y_train) + 2) // 4))
    evaluations = (
        ("train", y_train, predict_model(model, X_train)),
        ("full", y_test, full_prediction),
        ("legacy_ratio", y_test[:ratio_count], full_prediction[:ratio_count]),
    )
    rows = [{
        "protocol": protocol, "n_evaluation": len(truth),
        "selected_rounds": model.selected_rounds_,
        **statistics.metric_row(truth, pred),
    } for protocol, truth, pred in evaluations]
    return rows, full_prediction


def run_scale(X, y, config, tasks, models, *, jobs=1, quick=False, rounds_by_fit=None):
    """Use one outer split and model fit for all requested evaluations."""
    tasks = set(tasks)
    evaluate_fit = bool({"scale", "ablation"} & tasks)
    rounds_by_fit = rounds_by_fit or {}
    groups = feature_groups(X)
    X = X.astype(np.float32, copy=False)
    feature_sets = {
        "conditions": groups["conditions"],
        "structure": groups["descriptors"] + groups["fingerprint"],
    }
    performance, ablation = [], []
    resampling, attributions = defaultdict(dict), defaultdict(dict)
    for seed in config["seeds"]:
        train_pool, test = design.split_full(len(X), seed)
        sizes = design.percent_sizes(len(train_pool), config["training_steps"])
        truth = y[test]
        if "sensitivity" in tasks:
            counts = design.test_counts(sizes, len(test), tuple(config["fixed_test_sizes"]))
            permutations = design.test_permutations(len(test), seed, config["test_resamples"])
        if "kernelshap" in tasks and (
            min(sizes) < config["kernel_background_rows"] or len(test) < config["kernel_explain_rows"]
        ):
            raise ValueError("The grouped KernelSHAP row counts exceed an available training or test subset.")
        if "treeshap" in tasks and len(test) < config["tree_explain_rows"]:
            raise ValueError("The TreeSHAP row count exceeds the test pool.")

        for name in models:
            uses_grid = bool({"scale", "sensitivity", "ablation", "kernelshap"} & tasks)
            uses_grid |= "treeshap" in tasks and name in TREE_MODELS
            predictions = []
            for size in sizes if uses_grid else ():
                train = train_pool[:size]
                X_train, X_test = X.iloc[train], X.iloc[test]
                y_train = y[train]
                context = {"model": name, "seed": seed, "n_train": size}
                model = fit_model(
                    name, X_train, y_train, seed, jobs=jobs, quick=quick,
                    rounds=rounds_by_fit.get((seed, name, size, "combined")),
                )
                if evaluate_fit:
                    evaluated, pred = _evaluate(model, X_train, y_train, X_test, truth)
                if "sensitivity" in tasks:
                    predictions.append(pred if evaluate_fit else predict_model(model, X_test))
                if "scale" in tasks:
                    performance.extend({**context, **scores} for scores in evaluated)
                if "ablation" in tasks:
                    ablation.extend({**context, "feature_set": "combined", **scores} for scores in evaluated)
                    for key, cols in feature_sets.items():
                        subset_train, subset_test = X_train.loc[:, cols], X_test.loc[:, cols]
                        reduced = fit_model(
                            name, subset_train, y_train, seed, jobs=jobs, quick=quick,
                            rounds=rounds_by_fit.get((seed, name, size, key)),
                        )
                        reduced_scores, _ = _evaluate(reduced, subset_train, y_train, subset_test, truth)
                        ablation.extend({**context, "feature_set": key, **scores} for scores in reduced_scores)
                if "kernelshap" in tasks:
                    rng = np.random.RandomState(seed + 17)
                    background = rng.choice(size, size=config["kernel_background_rows"], replace=False)
                    attributions["grouped_kernelshap", name, size][seed] = (
                        interpretation.grouped_kernelshap(
                            model, X_train.iloc[background], X_test.iloc[:config["kernel_explain_rows"]],
                            groups, seed=seed, n_coalitions=config["kernel_random_coalitions"],
                        )
                    )
                if "treeshap" in tasks and name in TREE_MODELS:
                    attributions["treeshap", name, size][seed] = interpretation.treeshap(
                        name, model, X_test.iloc[:config["tree_explain_rows"]],
                    )
            if "sensitivity" in tasks:
                resampling[name][seed] = statistics.resample_scores(
                    truth, np.asarray(predictions), permutations, counts,
                )

    tables = {}
    if performance:
        frame = pd.DataFrame(performance)
        keys = ["model", "seed", "n_train"]
        r2 = frame.pivot(index=keys, columns="protocol", values="r2")
        gap = r2[["full", "legacy_ratio"]].rsub(r2["train"], axis=0)
        gap = gap.reset_index().melt(id_vars=keys, var_name="protocol", value_name="r2_gap")
        tables["learning_scores"] = frame
        tables["learning_intervals"] = _summarize(frame, ["model", "protocol", "n_train"])
        tables["fit_gap_intervals"] = _summarize(gap, ["model", "protocol", "n_train"], ("r2_gap",))
        tables["learning_gains"] = _learning_gain(frame[frame["protocol"] == "full"])
    if ablation:
        frame = pd.DataFrame(ablation)
        tables["feature_scores"] = frame
        tables["feature_intervals"] = _summarize(frame, ["model", "feature_set", "protocol", "n_train"])
    if resampling:
        tables.update(_resample_tables(resampling, sizes, counts, config["stage_boundary_target"]))
    if attributions:
        tables.update(_attribution_frames(attributions, groups, config["stability_top_k"]))
    return tables


def run_expansion(X, y, extractants, baseline, config, models, *, jobs=1, quick=False):
    """Fit paired addition routes at a shared budget and in the baseline test domain."""
    baseline_X, baseline_y, baseline_extractants = baseline
    baseline_indices = design.establish_lineage(
        X, y, extractants, baseline_X, baseline_y, baseline_extractants,
        feature_groups(X)["conditions"],
    )
    X = X.astype(np.float32, copy=False)
    rows = []
    for seed in config["expansion_seeds"]:
        splits = design.expansion_splits(
            extractants, baseline_indices, seed,
            budget=config["expansion_budget"], steps=config["expansion_steps"],
        )
        for route, fraction, n_added, train, val, test in splits:
            for name in models:
                validation = (X.iloc[val], y[val]) if name == "XGBoost" else None
                model = fit_model(
                    name, X.iloc[train], y[train], seed, jobs=jobs, quick=quick,
                    validation=validation,
                )
                rows.append({
                    "model": name, "seed": seed, "route": route, "fraction": fraction,
                    "n_added": n_added, "n_train": len(train), "n_test": len(test),
                    "selected_rounds": model.selected_rounds_,
                    **statistics.metric_row(y[test], predict_model(model, X.iloc[test])),
                })
    frame = pd.DataFrame(rows)
    paired = frame.pivot(
        index=["model", "seed", "fraction", "n_added"], columns="route", values=list(METRICS),
    )
    delta = (paired.xs("new", axis=1, level=1) -
             paired.xs("known", axis=1, level=1)).reset_index()
    return {
        "expansion_scores": frame,
        "expansion_intervals": _summarize(frame, ["model", "route", "fraction", "n_added"]),
        "expansion_paired_intervals": _summarize(delta, ["model", "fraction", "n_added"]),
    }


def _resample_tables(resampling, sizes, counts, boundary):
    rows, stage_rows = [], []
    for name, by_seed in resampling.items():
        seed_scores = list(by_seed.values())
        summary = statistics.resample_summary(seed_scores)
        for protocol, bands in summary.items():
            for pos, size in enumerate(sizes):
                for metric_pos, metric in enumerate(METRICS):
                    rows.append({
                        "model": name, "protocol": protocol, "n_train": size,
                        "n_test": counts[protocol][pos], "metric": metric,
                        **{key: values[pos, metric_pos] for key, values in bands.items()},
                    })
        if len(sizes) >= 5:
            stage = statistics.stage_sensitivity(seed_scores, sizes, boundary=boundary)
            stage_rows.extend({
                "model": name, "protocol": protocol, **band,
            } for protocol, band in stage.items())
    return {
        "test_resampling_intervals": pd.DataFrame(rows),
        "test_resampling_stages": pd.DataFrame(stage_rows),
    }
