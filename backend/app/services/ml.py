"""Machine learning: anomaly detection, clustering, regression and classification (scikit-learn).

Honesty rules built into every result:
* reproducible - every random choice uses ``RANDOM_STATE``; large tables are sampled deterministically;
* the held-out test set is never used to choose a model (cross-validation on the training split is);
* every supervised result is shown next to a naive baseline, so "good" is always relative;
* feature importance is permutation importance on the test set, reported per ORIGINAL column;
* warnings for leakage-like features, small samples, weak cluster structure and rare classes.
"""

import logging
import math

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)  # fmt: skip
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.exceptions import BadRequestError
from app.services.datastore import DatasetContext, json_safe

logger = logging.getLogger(__name__)
RANDOM_STATE = 42
MIN_ROWS = 30
MAX_TRAIN_ROWS = 20_000
MAX_CATEGORY_LEVELS = 50
MAX_CLASSES = 20
MIN_CLASS_SIZE = 5
_ID_LIKE_UNIQUE = 0.95


def _f(x) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else round(float(x), 6)


def _stride_sample(df: pd.DataFrame, limit: int) -> tuple[pd.DataFrame, bool]:
    if len(df) <= limit:
        return df, False
    return df.iloc[:: math.ceil(len(df) / limit)], True


# ---------------------------------------------------------------- feature prep
def numeric_columns(ctx: DatasetContext, requested: list[str] | None) -> list[str]:
    cols = requested or ctx.names("numeric")
    for c in cols:
        if ctx.col(c).detected_type != "numeric":
            raise BadRequestError(f"Column '{c}' is {ctx.col(c).detected_type}; this analysis needs numeric columns.")
    return cols


def build_features(
    df: pd.DataFrame, ctx: DatasetContext, features: list[str]
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Return X (datetimes expanded), numeric cols, categorical cols, and notes about dropped columns."""
    notes: list[str] = []
    X = pd.DataFrame(index=df.index)
    num, cat = [], []
    for name in features:
        meta, s = ctx.col(name), df[name]
        if s.notna().sum() == 0:
            notes.append(f"'{name}' was ignored because it is empty.")
        elif s.nunique(dropna=True) < 2:
            notes.append(f"'{name}' was ignored because it has a single value.")
        elif meta.detected_type == "numeric":
            X[name] = s.astype("float64")
            num.append(name)
        elif meta.detected_type == "boolean":
            X[name] = s.astype("Int64").astype("float64")
            num.append(name)
        elif meta.detected_type == "datetime":
            for part, vals in (("year", s.dt.year), ("month", s.dt.month), ("dayofweek", s.dt.day_of_week)):
                if vals.nunique(dropna=True) > 1:  # a derived part that never varies (e.g. one year) is noise
                    X[f"{name}__{part}"] = vals.astype("float64")
                    num.append(f"{name}__{part}")
        elif s.nunique() <= MAX_CATEGORY_LEVELS and s.nunique() / max(1, s.notna().sum()) < _ID_LIKE_UNIQUE:
            X[name] = s.astype("object").map(lambda v: np.nan if pd.isna(v) else str(v))
            cat.append(name)
        else:
            notes.append(f"'{name}' was ignored because it has too many distinct text values (likely an identifier).")
    return X, num, cat, notes


def preprocessor(num: list[str], cat: list[str]) -> ColumnTransformer:
    steps = []
    if num:
        steps.append(
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num)
        )
    if cat:
        steps.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat,
            )
        )
    return ColumnTransformer(steps)


def _origin(feature: str) -> str:
    return feature.split("__")[0]


def _aggregate_importance(names: list[str], values: np.ndarray, std: np.ndarray, ctx: DatasetContext) -> list[dict]:
    agg: dict[str, float] = {}
    for n, v in zip(names, values, strict=True):
        agg[_origin(n)] = agg.get(_origin(n), 0.0) + max(float(v), 0.0)
    total = sum(agg.values()) or 1.0
    return [{"feature": k, "original_name": ctx.col(k).original_name, "importance": round(v, 6), "share_pct": round(100 * v / total, 2)}
            for k, v in sorted(agg.items(), key=lambda kv: -kv[1])]  # fmt: skip


# --------------------------------------------------------------------- anomaly
def run_anomaly(
    df: pd.DataFrame, ctx: DatasetContext, columns: list[str] | None, contamination: float
) -> tuple[dict, pd.DataFrame]:
    cols = numeric_columns(ctx, columns)
    X, num, _, notes = build_features(df, ctx, cols)
    if not num:
        raise BadRequestError("Anomaly detection needs at least one numeric column with varying values.")
    data, sampled = _stride_sample(X[num], MAX_TRAIN_ROWS * 5)
    if len(data) < MIN_ROWS:
        raise BadRequestError(f"At least {MIN_ROWS} rows are needed for anomaly detection (found {len(data)}).")
    pre = preprocessor(num, [])
    Z = pre.fit_transform(data)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=RANDOM_STATE).fit(Z)
    score = -model.score_samples(Z)  # higher = more anomalous
    flag = model.predict(Z) == -1
    scaler = pre.named_transformers_["num"]["scale"]
    imputed = pre.named_transformers_["num"]["impute"].transform(data)
    z = (imputed - scaler.mean_) / np.where(scaler.scale_ == 0, 1, scaler.scale_)

    order = np.argsort(-score)[:50]
    top = []
    for i in order:
        if not flag[i]:
            break
        contrib = sorted(zip(num, z[i], strict=True), key=lambda t: -abs(t[1]))[:3]
        reasons = [
            f"{ctx.col(_origin(n)).original_name if '__' not in n else n} is {abs(v):.1f} std {'above' if v > 0 else 'below'} the mean"
            for n, v in contrib
            if abs(v) >= 1.5
        ]
        top.append(
            {
                "row": int(data.index[i]),
                "score": _f(score[i]),
                "values": {c: json_safe(data.iloc[i][c]) for c in num[:8]},
                "reasons": reasons or ["unusual combination of values across columns"],
            }
        )
    out = data.copy()
    out["anomaly_score"], out["is_anomaly"] = score, flag
    result = {
        "kind": "anomaly",
        "columns": num,
        "rows_analysed": int(len(data)),
        "n_anomalies": int(flag.sum()),
        "anomaly_pct": round(100 * flag.mean(), 2),
        "contamination": contamination,
        "top_anomalies": top,
        "score_threshold": _f(np.min(score[flag])) if flag.any() else None,
        "notes": notes,
        "warnings": (["Rows were sampled for analysis."] if sampled else []),
        "method": "Isolation Forest (200 trees, random_state=42) on median-imputed, standardised numeric columns.",
    }
    return result, out


# ------------------------------------------------------------------ clustering
def _describe_cluster(z_row: np.ndarray, names: list[str], ctx: DatasetContext) -> str:
    picks = sorted(zip(names, z_row, strict=True), key=lambda t: -abs(t[1]))[:2]
    parts = [
        f"{'high' if v > 0 else 'low'} {ctx.col(_origin(n)).original_name if '__' not in n else n}"
        for n, v in picks
        if abs(v) >= 0.5
    ]
    return ", ".join(parts) or "close to the overall average"


def run_clustering(
    df: pd.DataFrame, ctx: DatasetContext, columns: list[str] | None, k: int | None, max_k: int
) -> tuple[dict, pd.DataFrame]:
    cols = numeric_columns(ctx, columns)
    X, num, _, notes = build_features(df, ctx, cols)
    if len(num) < 2:
        raise BadRequestError("Clustering needs at least two numeric columns with varying values.")
    data, sampled = _stride_sample(X[num], MAX_TRAIN_ROWS)
    if len(data) < MIN_ROWS:
        raise BadRequestError(f"At least {MIN_ROWS} rows are needed for clustering (found {len(data)}).")
    pre = preprocessor(num, [])
    Z = pre.fit_transform(data)
    sil_rows = np.arange(len(Z)) if len(Z) <= 5000 else np.arange(0, len(Z), math.ceil(len(Z) / 5000))

    def fit(kk: int):
        m = KMeans(n_clusters=kk, n_init=10, random_state=RANDOM_STATE).fit(Z)
        return m, float(silhouette_score(Z[sil_rows], m.labels_[sil_rows]))

    candidates = []
    if k is None:
        for kk in range(2, min(max_k, max(2, len(data) // 10)) + 1):
            m, sil = fit(kk)
            candidates.append({"k": kk, "silhouette": round(sil, 4), "inertia": round(float(m.inertia_), 2)})
        k = max(candidates, key=lambda c: c["silhouette"])["k"]
    model, sil = fit(k)
    labels = model.labels_
    warnings = [f"Rows were sampled ({len(data):,}) for clustering."] if sampled else []
    if sil < 0.25:
        warnings.append(
            f"Silhouette score {sil:.2f} is low: the data has no clear cluster structure, so these groups are weak."
        )
    elif sil < 0.5:
        warnings.append(
            f"Silhouette score {sil:.2f} indicates only weak structure: treat these clusters as a convenient "
            "segmentation, not as natural groups."
        )

    imputed = pre.named_transformers_["num"]["impute"].transform(data)
    profiles = []
    for c in range(k):
        mask = labels == c
        centroid_z = model.cluster_centers_[c]
        profiles.append({
            "cluster": c, "size": int(mask.sum()), "share_pct": round(100 * mask.mean(), 2),
            "description": _describe_cluster(centroid_z, num, ctx),
            "means": {n: _f(imputed[mask][:, j].mean()) for j, n in enumerate(num)},
            "z_scores": {n: _f(centroid_z[j]) for j, n in enumerate(num)},
        })  # fmt: skip
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    proj = pca.transform(Z)
    keep = np.arange(len(Z)) if len(Z) <= 2000 else np.arange(0, len(Z), math.ceil(len(Z) / 2000))
    out = data.copy()
    out["cluster"] = labels
    result = {
        "kind": "clustering",
        "columns": num,
        "k": int(k),
        "k_was_chosen": bool(candidates),
        "k_candidates": candidates,
        "silhouette": round(sil, 4),
        "inertia": round(float(model.inertia_), 2),
        "rows_analysed": int(len(data)),
        "profiles": profiles,
        "notes": notes,
        "warnings": warnings,
        "projection": {
            "x": [_f(v) for v in proj[keep, 0]],
            "y": [_f(v) for v in proj[keep, 1]],
            "cluster": [int(v) for v in labels[keep]],
            "explained_variance_pct": [round(100 * float(v), 2) for v in pca.explained_variance_ratio_],
        },
        "method": "K-Means (n_init=10, random_state=42) on median-imputed, standardised numeric columns; k by best silhouette.",
    }
    return result, out


# ------------------------------------------------------------------ supervised
def infer_task(ctx: DatasetContext, target: str, requested: str) -> str:
    kind = ctx.col(target).detected_type
    natural = "regression" if kind == "numeric" else "classification" if kind in ("categorical", "boolean") else None
    if natural is None:
        raise BadRequestError(
            f"'{target}' is {kind}, which cannot be predicted. Choose a numeric, categorical or boolean column."
        )
    if requested not in ("auto", natural):
        raise BadRequestError(f"'{target}' is {kind}, so it needs {natural}, not {requested}.")
    return natural


def _models(task: str, which: str) -> dict:
    if task == "regression":
        all_models = {
            "linear": Ridge(alpha=1.0),
            "forest": RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
        }
    else:
        all_models = {"linear": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                      "forest": RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1)}  # fmt: skip
    return all_models if which == "auto" else {which: all_models[which]}


def run_supervised(df: pd.DataFrame, ctx: DatasetContext, target: str, features: list[str] | None, task_req: str, model_req: str,
                   test_size: float) -> tuple[dict, pd.DataFrame]:  # fmt: skip
    task = infer_task(ctx, target, task_req)
    feats = features or [c for c in ctx.names() if c != target]
    if target in feats:
        raise BadRequestError("The target column cannot also be a feature.")
    for f in feats:
        ctx.col(f)
    warnings: list[str] = []
    d = df.dropna(subset=[target])
    if len(d) < len(df):
        warnings.append(f"{len(df) - len(d):,} rows with a missing '{target}' were excluded.")
    y = d[target]
    if task == "classification":
        y = y.astype(str)
        sizes = y.value_counts()
        if sizes.size < 2:
            raise BadRequestError(f"'{target}' has only one class, so there is nothing to predict.")
        rare = sizes[sizes < MIN_CLASS_SIZE].index
        if len(rare):
            warnings.append(
                f"Classes with fewer than {MIN_CLASS_SIZE} rows were excluded: {', '.join(map(str, rare[:5]))}."
            )
            keep = ~y.isin(rare)
            d, y = d[keep], y[keep]
        if y.nunique() < 2:
            raise BadRequestError("After excluding rare classes fewer than two classes remain.")
        if y.nunique() > MAX_CLASSES:
            raise BadRequestError(f"'{target}' has {y.nunique()} classes; classification supports up to {MAX_CLASSES}.")
    if len(d) < MIN_ROWS:
        raise BadRequestError(f"At least {MIN_ROWS} usable rows are needed (found {len(d)}).")

    X, num, cat, notes = build_features(d, ctx, feats)
    if not (num or cat):
        raise BadRequestError(
            "No usable feature columns remain after removing empty, constant and identifier-like columns."
        )
    # leakage check: a feature (almost) identical to the target makes the model look perfect and useless
    for c in num:
        if task == "regression" and X[c].notna().sum() > 3 and abs(X[c].corr(y.astype("float64"))) >= 0.999:
            warnings.append(
                f"Possible leakage: '{_origin(c)}' is almost perfectly correlated with '{target}'. Results may be misleadingly good."
            )
    if task == "classification":
        for c in cat:
            table = pd.crosstab(X[c], y)
            if len(table) >= y.nunique() and (table.gt(0).sum(axis=1) == 1).all():
                warnings.append(f"Possible leakage: each value of '{c}' maps to exactly one '{target}' class.")

    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    sample_idx = np.arange(len(X))
    if len(X) > MAX_TRAIN_ROWS:
        sample_idx = sample_idx[:: math.ceil(len(X) / MAX_TRAIN_ROWS)]
        X, y = X.iloc[sample_idx].reset_index(drop=True), y.iloc[sample_idx].reset_index(drop=True)
        warnings.append(f"Rows were sampled ({len(X):,}) for training speed.")
    if len(X) < 100:
        warnings.append(f"Only {len(X)} rows: results are unstable. Treat them as indicative.")

    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify)
    folds = max(2, min(5, len(X_tr) // 10))
    scoring = "r2" if task == "regression" else "balanced_accuracy"

    fitted, cv_results = {}, []
    for name, estimator in _models(task, model_req).items():
        pipe = Pipeline([("prep", preprocessor(num, cat)), ("model", estimator)])
        cv = cross_val_score(pipe, X_tr, y_tr, cv=folds, scoring=scoring)
        cv_results.append({"model": name, "cv_score": round(float(cv.mean()), 4), "cv_std": round(float(cv.std()), 4)})
        fitted[name] = pipe.fit(X_tr, y_tr)
    chosen = max(cv_results, key=lambda r: r["cv_score"])["model"]  # chosen WITHOUT looking at the test set
    model = fitted[chosen]
    pred = model.predict(X_te)

    if task == "regression":
        base = np.full(len(y_te), float(y_tr.mean()))
        mae, base_mae = mean_absolute_error(y_te, pred), mean_absolute_error(y_te, base)
        metrics = {"r2": _f(r2_score(y_te, pred)), "mae": _f(mae), "rmse": _f(math.sqrt(mean_squared_error(y_te, pred))),
                   "baseline_mae": _f(base_mae), "baseline_r2": _f(r2_score(y_te, base)),
                   "mae_improvement_pct": _f(100 * (base_mae - mae) / base_mae) if base_mae else None}  # fmt: skip
        if metrics["r2"] is not None and metrics["r2"] < 0.1:
            warnings.append("R² is below 0.1: these features explain very little of the variation in the target.")
        extra = {}
        pred_all = model.predict(X)
        pred_col = {"predicted": pred_all, "residual": y.to_numpy() - pred_all}
    else:
        majority = y_tr.value_counts().idxmax()
        labels = sorted(y.unique())
        report = classification_report(y_te, pred, labels=labels, output_dict=True, zero_division=0)
        metrics = {"accuracy": _f(accuracy_score(y_te, pred)), "balanced_accuracy": _f(balanced_accuracy_score(y_te, pred)),
                   "macro_f1": _f(f1_score(y_te, pred, average="macro", zero_division=0)),
                   "baseline_accuracy": _f(float((y_te == majority).mean())), "baseline_class": str(majority)}  # fmt: skip
        if metrics["accuracy"] is not None and metrics["accuracy"] <= metrics["baseline_accuracy"]:
            warnings.append("The model is no more accurate than always predicting the most common class.")
        extra = {"classes": labels, "confusion_matrix": confusion_matrix(y_te, pred, labels=labels).tolist(),
                 "per_class": {str(k): {m: _f(v[m]) for m in ("precision", "recall", "f1-score", "support")} for k, v in report.items() if k in labels}}  # fmt: skip
        pred_all = model.predict(X)
        pred_col = {"predicted": pred_all}
        if hasattr(model, "predict_proba"):
            pred_col["confidence"] = model.predict_proba(X).max(axis=1)

    imp = permutation_importance(model, X_te, y_te, n_repeats=5, random_state=RANDOM_STATE, scoring=scoring, n_jobs=1)
    importance = _aggregate_importance(list(X.columns), imp.importances_mean, imp.importances_std, ctx)
    split = np.array(["train"] * len(X))
    split[X_te.index.to_numpy()] = "test"
    out = X.copy()
    out.insert(0, "split", split)
    out.insert(1, "actual", y.to_numpy())
    for i, (k, v) in enumerate(pred_col.items()):
        out.insert(2 + i, k, v)

    result = {
        "kind": task,
        "target": target,
        "target_original_name": ctx.col(target).original_name,
        "model": chosen,
        "model_comparison": cv_results,
        "model_selection": f"Chosen by {folds}-fold cross-validation on the training split ({scoring}); the test set was not used.",
        "features": [c for c in X.columns],
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "test_size": test_size,
        "metrics": metrics,
        "feature_importance": importance[:20],
        "notes": notes,
        "warnings": warnings,
        "method": "Permutation importance on the held-out test set (5 repeats), summed per original column.",
        **extra,
    }
    return result, out
