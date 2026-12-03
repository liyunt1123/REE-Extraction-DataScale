"""Regressor settings and training routines used in the data-scale study."""

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import Dataset, LGBMRegressor, cv as lightgbm_cv, early_stopping, log_evaluation
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import DMatrix, XGBRegressor, cv as xgboost_cv


MODEL_NAMES = (
    "Ridge",
    "RBF-SVR",
    "Random forest",
    "Extra trees",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "MLP",
)

XGBOOST_PARAMS = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "learning_rate": 0.057654287793523475,
    "max_depth": 8,
    "min_child_weight": 1.3233917277261937,
    "subsample": 0.9863031595308331,
    "colsample_bytree": 0.7436471994267226,
    "reg_lambda": 0.06876208391593361,
}

LIGHTGBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_lambda": 0.1,
    "verbosity": -1,
}

CATBOOST_PARAMS = {
    "learning_rate": 0.0546,
    "depth": 7,
    "l2_leaf_reg": 3.0,
    "loss_function": "RMSE",
    "verbose": False,
    "allow_writing_files": False,
}


def _boosting_rounds(name, X, y, seed, jobs, quick):
    if len(y) < 3:
        raise ValueError("Boosting round selection requires at least three training rows.")
    patience = 2 if quick else 50
    fold_seed = seed + 7000
    if name == "XGBoost":
        history = xgboost_cv(
            {**XGBOOST_PARAMS, "seed": seed, "nthread": jobs, "eval_metric": "rmse"},
            DMatrix(X, label=y, nthread=jobs),
            num_boost_round=6 if quick else 1200,
            nfold=3,
            stratified=False,
            shuffle=True,
            early_stopping_rounds=patience,
            verbose_eval=False,
            seed=fold_seed,
        )
        return max(1, len(history))

    folds = KFold(n_splits=3, shuffle=True, random_state=fold_seed)
    if name == "LightGBM":
        history = lightgbm_cv(
            {
                **LIGHTGBM_PARAMS,
                "metric": "rmse",
                "bagging_freq": 1,
                "seed": seed,
                "num_threads": jobs,
            },
            Dataset(X, label=y, free_raw_data=False),
            num_boost_round=6 if quick else 2000,
            folds=folds.split(X),
            callbacks=[early_stopping(patience, verbose=False), log_evaluation(0)],
        )
        return max(1, len(next(iter(history.values()))))

    fold_rounds = []
    for fold, (fit_rows, val_rows) in enumerate(folds.split(X)):
        model = CatBoostRegressor(
            **CATBOOST_PARAMS,
            iterations=6 if quick else 2500,
            random_seed=seed + fold,
            thread_count=jobs,
        )
        model.fit(
            X[fit_rows],
            y[fit_rows],
            eval_set=(X[val_rows], y[val_rows]),
            early_stopping_rounds=2 if quick else 75,
        )
        fold_rounds.append(max(1, model.get_best_iteration() + 1))
    return int(np.median(fold_rounds))


def _mlp(seed, iterations, tune, quick):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size="auto" if quick else 128,
                learning_rate_init=5e-4,
                max_iter=iterations,
                early_stopping=tune,
                validation_fraction=0.15,
                n_iter_no_change=(2 if quick else 20) if tune else 10,
                random_state=seed,
            ),
        ),
        transformer=StandardScaler(),
    )


def fit_model(name, X, y, seed, *, rounds=None, quick=False, jobs=1, validation=None):
    """Fit a fresh estimator and attach its selected iteration count.

    Supply a prior iteration count to refit a tuned model. For the expansion
    protocol, XGBoost instead accepts a fixed validation pair for early stopping.
    Positional array conversion retains the source model's feature ordering.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}. Choose from {MODEL_NAMES}.")
    if jobs < 1:
        raise ValueError("jobs must be positive.")
    if rounds is not None and (not isinstance(rounds, (int, np.integer)) or rounds < 1):
        raise ValueError("rounds must be a positive integer.")
    if validation is not None and name != "XGBoost":
        raise ValueError("Fixed validation is available for XGBoost expansion fits.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)
    selected = None
    fit_args = {}

    if name == "Ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    elif name == "RBF-SVR":
        model = make_pipeline(
            StandardScaler(), SVR(C=10.0, epsilon=0.05, gamma="scale", cache_size=4096)
        )
    elif name in ("Random forest", "Extra trees"):
        estimator = RandomForestRegressor if name == "Random forest" else ExtraTreesRegressor
        selected = rounds if rounds is not None else (6 if quick else 500)
        model = estimator(n_estimators=selected, max_features=1.0, random_state=seed, n_jobs=jobs)
    elif name == "MLP":
        selected = rounds
        if selected is None:
            if len(y) < 7:
                raise ValueError("MLP tuning requires at least seven training rows for validation.")
            tuner = _mlp(seed, 6 if quick else 500, tune=True, quick=quick).fit(X, y)
            selected = int(tuner.regressor_.named_steps["mlpregressor"].n_iter_)
        model = _mlp(seed, selected, tune=False, quick=quick)
    elif name == "XGBoost" and validation is not None:
        selected = rounds if rounds is not None else (6 if quick else 800)
        model = XGBRegressor(
            **XGBOOST_PARAMS,
            n_estimators=selected,
            early_stopping_rounds=2 if quick else 50,
            random_state=seed,
            n_jobs=jobs,
            verbosity=0,
        )
        X_val, y_val = validation
        fit_args = {
            "eval_set": [(np.asarray(X_val, dtype=np.float32), np.asarray(y_val, dtype=np.float64))],
            "verbose": False,
        }
    else:
        selected = rounds if rounds is not None else _boosting_rounds(name, X, y, seed, jobs, quick)
        if name == "XGBoost":
            model = XGBRegressor(
                **XGBOOST_PARAMS,
                n_estimators=selected,
                random_state=seed,
                n_jobs=jobs,
                verbosity=0,
            )
        elif name == "LightGBM":
            # The original final fit used the default subsample_freq of zero.
            model = LGBMRegressor(
                **LIGHTGBM_PARAMS,
                n_estimators=selected,
                random_state=seed,
                n_jobs=jobs,
            )
        else:
            model = CatBoostRegressor(
                **CATBOOST_PARAMS,
                iterations=selected,
                random_seed=seed,
                thread_count=jobs,
            )

    model.fit(X, y, **fit_args)
    model.selected_rounds_ = model.best_iteration + 1 if validation is not None else selected
    return model


def predict_model(model, X):
    """Predict from features in the same positional order used during fitting."""
    X = np.asarray(X)
    if isinstance(model, LGBMRegressor):
        prediction = model.booster_.predict(X, num_threads=model.n_jobs)
    else:
        prediction = model.predict(X)
    return np.asarray(prediction).reshape(-1)
