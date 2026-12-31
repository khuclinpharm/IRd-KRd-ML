"""Fit the IRd and KRd models. Run: python model_development.py --config settings.json

Use local paths relative to the working directory. Supply one row per treatment
in the original order, with one index row per patient. Code progression or death
by day 730 as 1, event-free follow-up through day 730 as 0, and earlier censoring
as missing. Use numeric baseline predictors before imputation.

Only aggregate results are saved. Binary validation uses known outcomes.
The separate peer review package includes analyses of censored follow-up using IPCW.
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier


# Study settings
TEMPORAL_START = "2023-09-01"
CV_SEEDS = (26121400, 26121401, 26121402)
N_FOLDS = 5
MODEL_SEED = 261215
BOOTSTRAP_SEED = 202612141
REGIMENS = ("IRd", "KRd")
ROLES = ("subject_key", "group_key", "index_date", "outcome", "index_flag")
METRICS = (
    "AUROC", "Brier", "sensitivity", "specificity", "mean_predicted_risk",
    "observed_event_rate", "calibration_intercept_fixed_slope",
    "calibration_intercept", "calibration_slope", "null_brier", "log_loss",
)


def run(data, features, groups, repeats=3, bootstrap=2000, *, return_scores=False):
    """Use load_data output. Optional patient scores stay in memory for the clinical analyses."""
    if repeats != len(CV_SEEDS) or type(bootstrap) is not int or bootstrap < 0:
        raise ValueError("Use three repetitions and a nonnegative integer bootstrap count.")
    if type(return_scores) is not bool:
        raise ValueError("Set return_scores to True or False.")

    # Development and temporal cohorts
    data = load_data({"features": features, "groups": groups}, data)
    X = data[list(features)].to_numpy(dtype=float)
    y = data.outcome.to_numpy(dtype=float)
    treatment = data.group_key.to_numpy()
    index = data.index_flag.to_numpy(dtype=bool)
    dev = np.flatnonzero(data.cohort.eq("development"))
    temporal = np.flatnonzero(data.cohort.eq("temporal"))
    eligible = [(treatment[dev] == group) & np.isfinite(y[dev]) for group in groups]

    # IRd elastic net
    ird_model = LogisticRegression(
        C=0.1,
        l1_ratio=0.25,
        class_weight="balanced",
        solver="saga",
        max_iter=5000,
        tol=1e-5,
        random_state=MODEL_SEED,
    )

    # KRd XGBoost
    krd_model = XGBClassifier(
        objective="binary:logistic",
        n_estimators=200,
        max_depth=5,
        min_child_weight=1,
        learning_rate=0.03,
        reg_lambda=10,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=MODEL_SEED,
        n_jobs=1,
        verbosity=0,
    )
    models = [ird_model, krd_model]

    # Repeated 5-fold cross-validation
    oof = np.full((repeats, len(dev), 2), np.nan)
    with threadpool_limits(limits=1):
        for r, seed in enumerate(CV_SEEDS):
            folds = group_folds(data, dev, N_FOLDS, seed)
            if r == 0:
                first_folds = folds

            for fold in range(N_FOLDS):
                test = folds[dev] == fold
                for j, model in enumerate(models):
                    train = dev[eligible[j] & ~test]
                    X_train, state = preprocess(X[train])
                    X_test, _ = preprocess(X[dev[test]], state)
                    y_train = y[train].astype(int)
                    if np.unique(y_train).size != 2:
                        raise ValueError("Each training fold needs both outcome classes.")
                    fitted = clone(model)
                    fitted.fit(X_train, y_train)
                    oof[r, test, j] = fitted.predict_proba(X_test)[:, 1]

        if not np.all((oof >= 0) & (oof <= 1)):
            raise ValueError("Check the out-of-fold probabilities.")

        # Median risk scores across all development records
        cuts = np.median(oof, axis=1)
        cut = cuts[0]

        # Refit each model using all eligible development records
        final_models = []
        for j, model in enumerate(models):
            train = dev[eligible[j]]
            X_train, state = preprocess(X[train])
            y_train = y[train].astype(int)
            model.fit(X_train, y_train)
            final_models.append((model, state))

        # Apply the frozen models to temporal or virtual patients
        def score_fn(X_test):
            if isinstance(X_test, pd.DataFrame) and list(X_test.columns) != list(features):
                raise ValueError("Use the configured predictor order.")
            values = np.asarray(X_test, dtype=float)
            if values.ndim != 2 or values.shape[1] != len(features) or np.isinf(values).any():
                raise ValueError("Check the number and values of the baseline predictors.")
            probabilities = np.empty((len(values), 2))
            for j, (model, state) in enumerate(final_models):
                X_scaled, _ = preprocess(values, state)
                probabilities[:, j] = model.predict_proba(X_scaled)[:, 1]
            if not np.all((probabilities >= 0) & (probabilities <= 1)):
                raise ValueError("Check the final model probabilities.")
            return probabilities

        scores = np.empty((len(data), 2))
        scores[dev] = oof[0]
        scores[temporal] = score_fn(X[temporal])

    # Risk groups in IRd, KRd order
    high = scores > cut
    ird_risk = np.where(high[:, 0], "H", "L")
    krd_risk = np.where(high[:, 1], "H", "L")
    pair = np.char.add(ird_risk, krd_risk)

    report = {
        "candidate_predictors": len(features),
        "temporal_start": TEMPORAL_START,
        "folds": N_FOLDS,
        "repetitions": repeats,
        "bootstrap_replicates": bootstrap,
        "groups": {},
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for j, group in enumerate(groups):
        # Development performance
        known = eligible[j]
        y_dev = y[dev[known]]
        cv_results = []
        for r, seed in enumerate(CV_SEEDS):
            values = metrics(y_dev, oof[r, known, j], cuts[r, j])
            row = {k: float(v) if np.isfinite(v) else None for k, v in zip(METRICS, values)}
            cv_results.append({
                "repeat": r + 1,
                "seed": seed,
                "threshold": cuts[r, j],
                "calibration_fit_success": row["calibration_slope"] is not None,
                **row,
            })

        # Agreement across the three partitions
        high_dev = oof[:, index[dev], j] > cuts[:, j, None]
        same = np.all(high_dev == high_dev[0], axis=0)
        agreement = {
            "patients": len(same),
            "agree_all_three_n": int(same.sum()),
            "fraction_agree_all_three_repeats": same.mean(),
            "mean_pairwise_agreement": np.mean([a == b for a, b in combinations(high_dev, 2)]),
        }

        # Temporal validation with known day-730 outcomes
        patients = temporal[(treatment[temporal] == group) & index[temporal]]
        test = patients[np.isfinite(y[patients])]
        y_test = y[test]
        y_pred_prob = scores[test, j]
        point = metrics(y_test, y_pred_prob, cut[j])

        # Patient bootstrap within each regimen
        estimates = np.full((bootstrap, len(METRICS)), np.nan)
        if len(test):
            for b in range(bootstrap):
                rows = rng.integers(len(test), size=len(test))
                estimates[b] = metrics(y_test[rows], y_pred_prob[rows], cut[j])

        temporal_results = {}
        for name, value, draws in zip(METRICS, point, estimates.T):
            valid = draws[np.isfinite(draws)]
            bounds = [None, None]
            if len(valid) and np.isfinite(value):
                bounds = np.quantile(valid, [0.025, 0.975]).tolist()
            temporal_results[name] = {
                "estimate": float(value) if np.isfinite(value) else None,
                "ci95": bounds,
                "valid_bootstrap": len(valid),
            }

        _, state = final_models[j]
        report["groups"][f"group_{j + 1}"] = {
            "regimen": REGIMENS[j],
            "classifier": ("elastic net logistic regression", "XGBoost")[j],
            "retained_predictors": len(state["columns"]),
            "missingness_indicators": int(state["indicators"].sum()),
            "threshold": cut[j],
            "high_risk_rule": "score > threshold",
            "known_development_records": len(y_dev),
            "development_events": int(y_dev.sum()),
            "development_oof": cv_results,
            "mean_development_auroc": np.mean([row["AUROC"] for row in cv_results]),
            "development_agreement": agreement,
            "temporal_patients": len(patients),
            "known_temporal_patients": len(test),
            "temporal_events": int(y_test.sum()),
            "temporal": temporal_results,
        }

    # Count treatments and patients separately
    cohorts = {"development": dev, "temporal": temporal, "pooled": np.arange(len(data))}
    for name, rows in cohorts.items():
        for unit, subset in (("record", rows), ("patient", rows[index[rows]])):
            report[f"{name}_paired_{unit}_counts"] = {
                label: int((pair[subset] == label).sum()) for label in ("LL", "LH", "HL", "HH")
            }

    result = {"report": report}
    if return_scores:
        frame = data[["subject_key", "group_key", "cohort", "outcome", "index_flag"]].copy()
        frame[["score_ird", "score_krd"]] = scores
        frame[["high_ird", "high_krd"]] = high
        frame["pair"] = pair
        result.update(scores=frame, cut=cut.copy(), folds=first_folds, score_fn=score_fn)
    return result


def load_data(settings, data=None):
    features = settings["features"]
    groups = settings["groups"]
    columns = settings["columns"] if data is None else {name: name for name in ROLES}
    clinical = settings.get("clinical", {})
    # Input columns
    if settings.get("temporal_start", TEMPORAL_START) != TEMPORAL_START or settings.get("repeats", 3) != 3:
        raise ValueError("Use the study date split and three cross-validation repetitions.")
    if not isinstance(columns, dict) or set(columns) != set(ROLES) or not isinstance(clinical, dict):
        raise ValueError("Check the column mapping in the settings file.")
    for names in (list(columns.values()), groups, features):
        if (not isinstance(names, (list, tuple)) or not names
                or not all(isinstance(name, str) and name.strip() for name in names)
                or len(names) != len(set(names))):
            raise ValueError("Use distinct, nonempty column names and treatment labels.")
    reserved = set(ROLES) | set(columns.values()) | {"cohort"}
    if not all(isinstance(name, str) for name in clinical.values()):
        raise ValueError("Map clinical fields to column names.")
    if set(features) & (reserved | set(clinical.values())):
        raise ValueError("Keep identifiers, outcomes and response fields out of baseline predictors.")

    if data is None:
        path = Path(settings["input_csv"])
        fields = [*columns.values(), *features]
        with path.open(encoding="utf-8-sig", newline="") as file:
            header = next(csv.reader(file), [])
        if not set(fields).issubset(header) or len(header) != len(set(header)):
            raise ValueError("Check the CSV header for missing or duplicate column names.")

        data = pd.read_csv(
            path,
            usecols=fields,
            dtype={name: "string" for name in columns.values()},
            keep_default_na=False,
            na_values={name: ["", "NA", "NaN", "N/A"] for name in [columns["outcome"], *features]},
            float_precision="round_trip",
            encoding="utf-8-sig",
            skip_blank_lines=False,
        )
        data = data.rename(columns={name: role for role, name in columns.items()})

    if not data.columns.is_unique or not set([*ROLES, *features]).issubset(data.columns):
        raise ValueError("Map each predictor and metadata field to a distinct column.")

    # Patient identifiers and treatment groups
    fields = [*ROLES, *features]
    if "cohort" in data:
        fields.append("cohort")
    data = data[fields].copy()
    for key in ("subject_key", "group_key"):
        label = data[key].astype("string")
        if label.isna().any() or label.str.strip().eq("").any() or label.ne(label.str.strip()).any():
            raise ValueError("Subject and treatment keys must be nonempty and trimmed.")
        data[key] = label
    if len(groups) != 2 or set(data.group_key) != set(groups):
        raise ValueError("Specify both treatment labels in IRd, KRd order.")
    flags = pd.to_numeric(data.index_flag, errors="coerce")
    if not flags.isin([0, 1]).all() or not flags.groupby(data.subject_key).sum().eq(1).all():
        raise ValueError("Flag exactly one index treatment per patient.")

    # Development and temporal validation
    numeric = ["outcome", *features]
    data[numeric] = data[numeric].apply(pd.to_numeric).astype(float)
    if np.isinf(data[numeric].to_numpy()).any() or not data.outcome.dropna().isin([0, 1]).all():
        raise ValueError("Use finite or missing predictors and outcomes of 0, 1 or missing.")
    data["index_flag"] = flags.astype(bool)
    dates = pd.to_datetime(data.index_date, format="%Y-%m-%d", errors="coerce")
    cohort = np.where(dates < TEMPORAL_START, "development", "temporal")
    if dates.isna().any() or ("cohort" in data and not data.cohort.eq(cohort).fillna(False).all()):
        raise ValueError("Check treatment dates and the temporal boundary.")
    data["cohort"] = cohort
    if data.cohort.nunique() != 2 or data.groupby("subject_key").cohort.nunique().gt(1).any():
        raise ValueError("Development and temporal cohorts must be nonempty and disjoint by patient.")
    return data


def group_folds(data, rows, n_splits=N_FOLDS, seed=CV_SEEDS[0]):
    """Assign whole subjects using the first input record for stratification."""
    rows = np.sort(np.asarray(rows, dtype=int))
    patients = data.iloc[rows].drop_duplicates("subject_key")
    strata = patients.group_key.astype(str) + "_" + patients.outcome.fillna(-1).astype(str)
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    assignment = np.full(len(patients), -1, dtype=int)
    for fold, (_, valid) in enumerate(splitter.split(patients, strata)):
        assignment[valid] = fold
    by_subject = pd.Series(assignment, index=patients.subject_key)
    folds = data.subject_key.map(by_subject).fillna(-1).to_numpy(dtype=int)
    if not np.array_equal(np.flatnonzero(folds >= 0), rows):
        raise ValueError("Grouped folds must include all records of each selected subject.")
    return folds


def preprocess(X, state=None):
    # Fit on the training fold and reuse its medians and scaler for testing
    training = state is None
    if training:
        columns = np.flatnonzero(np.isnan(X).mean(axis=0) <= 0.85)
        observed = X[:, columns]
        columns = columns[np.nanmax(observed, axis=0) > np.nanmin(observed, axis=0)]
        if not len(columns):
            raise ValueError("No variable predictors remain in this training fold.")
        state = {
            "columns": columns,
            "median": np.nanmedian(X[:, columns], axis=0),
            "indicators": np.isnan(X[:, columns]).any(axis=0),
        }

    values = X[:, state["columns"]]
    missing = np.isnan(values)
    filled = np.where(missing, state["median"], values)
    X = np.column_stack((filled, missing[:, state["indicators"]]))
    if training:
        state["scaler"] = StandardScaler().fit(X)
    return state["scaler"].transform(X), state


def metrics(y, probability, threshold):
    if not len(y):
        return np.full(len(METRICS), np.nan)

    positive = y == 1
    high = probability > threshold
    rate = y.mean()
    auc = fixed = intercept = slope = np.nan
    if positive.any() and not positive.all():
        auc = roc_auc_score(y, probability)

        # Calibration intercept and slope
        z = logit(np.clip(probability, 1e-8, 1 - 1e-8))
        fixed = brentq(lambda a: np.sum(expit(z + a) - y), -50, 50)
        cases, controls = z[positive], z[~positive]
        if cases.min() < controls.max() and controls.min() < cases.max():
            design = np.column_stack((np.ones(len(y)), z))

            def objective(beta):
                eta = design @ beta
                return np.sum(np.logaddexp(0, eta) - y * eta), design.T @ (expit(eta) - y)

            fit = minimize(objective, [0.0, 1.0], method="BFGS", jac=True, tol=1e-7)
            if fit.success:
                intercept, slope = fit.x

    loss = -np.log(np.clip(np.where(positive, probability, 1 - probability), 1e-15, 1)).mean()
    return np.array([
        auc, np.mean((y - probability) ** 2),
        high[positive].mean() if positive.any() else np.nan,
        (~high[~positive]).mean() if (~positive).any() else np.nan,
        probability.mean(), rate, fixed, intercept, slope, rate * (1 - rate), loss,
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit and evaluate the IRd and KRd models.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8-sig"))
    output = Path(settings["output_directory"])
    if output.exists():
        raise FileExistsError("Choose a new output directory.")

    data = load_data(settings)
    result = run(data, settings["features"], settings["groups"], bootstrap=settings.get("bootstrap", 2000))

    # Save aggregate results only
    output.mkdir(parents=True, exist_ok=False)
    (output / "model_report.json").write_text(
        json.dumps(result["report"], indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
