"""Command line interface for the training-set scale experiments."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from .experiments import TASKS, TREE_MODELS, run_expansion, run_scale
from .features import CONDITION_COLUMNS, clean_rows, prepare_frame
from .models import MODEL_NAMES

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "experiment.json"


def _read_rounds(path):
    if path is None:
        return {}
    cols = ["seed", "model", "n_train", "feature_set", "rounds"]
    table = pd.read_csv(path, usecols=cols)
    if table.isna().any().any() or table.duplicated(cols[:-1]).any():
        raise ValueError("Iteration counts must have unique, complete fit keys.")
    result = {}
    for row in table.itertuples(index=False):
        if (row.seed != int(row.seed) or row.n_train != int(row.n_train)
                or row.rounds != int(row.rounds) or row.rounds < 1):
            raise ValueError("Iteration count rows require integer keys and positive integer rounds.")
        if row.model not in ("XGBoost", "LightGBM", "CatBoost", "MLP"):
            raise ValueError("Iteration counts apply to XGBoost, LightGBM, CatBoost and MLP.")
        if row.feature_set not in ("combined", "conditions", "structure"):
            raise ValueError("Iteration counts require a recognized feature set.")
        result[int(row.seed), row.model, int(row.n_train), row.feature_set] = int(row.rounds)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Full experimental input CSV.")
    parser.add_argument("--baseline", type=Path, help="Smaller baseline CSV for expansion.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for numerical tables.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Experiment settings JSON.")
    parser.add_argument("--rounds", type=Path, help="Optional input CSV of preselected fit iterations.")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--jobs", type=int, default=1, help="Worker threads per fit.")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least one.")
    if "expansion" in args.tasks and args.baseline is None:
        parser.error("--baseline is required for the expansion task.")
    if "treeshap" in args.tasks and not set(args.models).intersection(TREE_MODELS):
        parser.error("The treeshap task requires XGBoost or CatBoost.")
    models = tuple(dict.fromkeys(args.models))

    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config.update(json.loads(args.config.read_text(encoding="utf-8")))
    for key in ("seeds", "expansion_seeds"):
        seeds = config[key]
        if not seeds or len(set(seeds)) != len(seeds):
            parser.error(f"Configure one or more distinct values for {key}.")
    X, y, extractants = prepare_frame(
        pd.read_csv(args.input),
        target=config["target_column"], smiles=config["smiles_column"],
    )
    scale_tasks = set(args.tasks) - {"expansion"}
    tables = {}
    if scale_tasks:
        tables.update(run_scale(
            X, y, config, scale_tasks, models, jobs=args.jobs,
            rounds_by_fit=_read_rounds(args.rounds),
        ))
    if "expansion" in args.tasks:
        _, conditions, baseline_y, baseline_extractants = clean_rows(
            pd.read_csv(args.baseline),
            target=config["target_column"], smiles=config["baseline_smiles_column"],
        )
        baseline = (pd.DataFrame(conditions, columns=CONDITION_COLUMNS), baseline_y, baseline_extractants)
        tables.update(run_expansion(X, y, extractants, baseline, config, models, jobs=args.jobs))

    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        staging = Path(temporary)
        for name, table in tables.items():
            if not table.empty:
                table.to_csv(staging / f"{name}.csv", index=False)
        for file in staging.iterdir():
            file.replace(args.output / file.name)


if __name__ == "__main__":
    main()
