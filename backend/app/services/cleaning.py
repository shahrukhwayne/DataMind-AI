"""Data cleaning: apply a configuration to the ORIGINAL data, compare before/after, keep history.

* The original table is never modified.
* A cleaning run always starts from the original data, so applying the same config twice gives the
  same result (``result_hash`` proves it) and runs never stack in surprising ways.
* ``preview`` is a dry run; only ``apply`` writes a ``dc_*`` table.
"""

import hashlib
import json
import logging
import uuid

import numpy as np
import pandas as pd
from sqlalchemy import select

from app.config import Settings
from app.core.exceptions import BadRequestError
from app.db.models import CleaningRun, Dataset
from app.db.session import Database
from app.schemas.cleaning import CleaningConfig, CleaningOutcome, CleaningRunSummary
from app.services import outliers as outlier_lib
from app.services import quality as q
from app.services.datastore import ColumnMeta, DatasetContext, DataStore, json_safe
from app.services.schema_detection import describe_frame

logger = logging.getLogger(__name__)

_TYPE_AFTER = {"numeric": "numeric", "integer": "numeric", "datetime": "datetime", "boolean": "boolean", "text": "text"}


# ----------------------------------------------------------------- validation
def _validate(cfg: CleaningConfig, meta: dict[str, ColumnMeta]) -> None:
    def check(names, where: str) -> None:
        unknown = sorted(set(names) - set(meta))
        if unknown:
            raise BadRequestError(f"{where}: unknown column(s) {', '.join(unknown)}.")

    check(cfg.type_conversions, "type_conversions")
    check(cfg.normalize_columns or [], "normalize_columns")
    check(cfg.duplicate_subset or [], "duplicate_subset")
    check(cfg.outliers.columns or [], "outliers.columns")
    check(cfg.missing_rules, "missing_rules")

    def effective(col: str) -> str:
        return _TYPE_AFTER[cfg.type_conversions[col]] if col in cfg.type_conversions else meta[col].detected_type

    for col in set(meta):
        rule = cfg.missing_rules.get(col, cfg.missing_default)
        if rule.strategy in ("mean", "median") and col in cfg.missing_rules and effective(col) != "numeric":
            raise BadRequestError(f"Column '{col}' is not numeric, so '{rule.strategy}' cannot be used. Try 'mode'.")
        if rule.strategy == "constant" and rule.value is None:
            raise BadRequestError(f"missing_rules['{col}']: a constant value is required.")
    if cfg.missing_default.strategy == "constant" and cfg.missing_default.value is None:
        raise BadRequestError("missing_default: a constant value is required.")


def _is_text(s: pd.Series) -> bool:
    return not (
        pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s)
    )


# ------------------------------------------------------------------- the engine
def apply_config(
    df: pd.DataFrame, columns: list[ColumnMeta], cfg: CleaningConfig
) -> tuple[pd.DataFrame, list[dict], list[str]]:
    meta = {c.name: c for c in columns}
    _validate(cfg, meta)
    df = df.copy()
    ops: list[dict] = []
    warnings: list[str] = []

    def log(step: str, detail: str, rows: int = 0, cells: int = 0) -> None:
        ops.append({"step": step, "detail": detail, "rows_affected": int(rows), "cells_affected": int(cells)})

    text_cols = [c for c in df.columns if _is_text(df[c])]

    # 1. trim whitespace (blank strings become missing)
    if cfg.trim_whitespace:
        changed_cells = 0
        for c in text_cols:
            before = df[c]
            after = before.str.strip()
            changed_cells += int((before.notna() & (before != after)).sum())
            df[c] = after.mask(after == "")
        log("trim_whitespace", f"Trimmed whitespace in {len(text_cols)} text column(s).", cells=changed_cells)

    # 2. placeholder tokens -> missing
    if cfg.placeholders_to_null:
        tokens = {t.strip().lower() for t in (cfg.placeholder_tokens or q.PLACEHOLDER_TOKENS)}
        total = 0
        for c in text_cols:
            hit = df[c].notna() & df[c].str.strip().str.lower().isin(tokens)
            total += int(hit.sum())
            df[c] = df[c].mask(hit)
        log("placeholders_to_null", f"Replaced {total} placeholder value(s) with missing.", cells=total)

    # 3. type conversions
    for col, target in cfg.type_conversions.items():
        old = df[col]
        if target in ("numeric", "integer"):
            new = q.coerce_numeric(old)
            nn = new.dropna()
            if target == "integer":
                if len(nn) and bool((nn == nn.round()).all()):
                    new = new.astype("Int64")
                else:
                    warnings.append(f"Column '{col}' has fractional values, so it was kept as a decimal number.")
        elif target == "datetime":
            new = old if pd.api.types.is_datetime64_any_dtype(old) else q.coerce_datetime(old, cfg.dayfirst)
        elif target == "boolean":
            new = old.astype("boolean") if pd.api.types.is_bool_dtype(old) else q.coerce_boolean(old)
        else:
            new = old.astype("string")
        failed = int((old.notna() & new.isna()).sum())
        df[col] = new
        if failed:
            warnings.append(f"Column '{col}': {failed} value(s) could not be converted to {target} and became missing.")
        log("type_conversion", f"Converted '{col}' to {target}.", rows=failed, cells=int(old.notna().sum()))

    # 4. normalise inconsistent categories
    if cfg.normalize_categories:
        cols = cfg.normalize_columns or [c for c in df.columns if _is_text(df[c])]
        for c in cols:
            if not _is_text(df[c]):
                continue
            mapping = {
                v["value"]: g["canonical"]
                for g in q.category_groups(df[c].dropna().astype(str), cfg.fuzzy_threshold)
                for v in g["variants"]
                if v["value"] != g["canonical"]
            }
            if mapping:
                changed = int(df[c].isin(mapping).sum())
                df[c] = df[c].replace(mapping)
                log("normalize_categories", f"Merged {len(mapping)} variant(s) in '{c}'.", cells=changed)

    # 5. drop sparse columns
    if cfg.drop_columns_missing_over is not None and len(df):
        pct = df.isna().mean() * 100
        dropped = [c for c in df.columns if pct[c] > cfg.drop_columns_missing_over]
        if dropped:
            df = df.drop(columns=dropped)
            log(
                "drop_columns",
                f"Dropped {len(dropped)} column(s) with > {cfg.drop_columns_missing_over}% missing: "
                f"{', '.join(dropped)}.",
            )

    # 6. duplicates
    if cfg.drop_duplicates:
        subset = [c for c in (cfg.duplicate_subset or []) if c in df.columns] or None
        dup = df.duplicated(subset=subset, keep=cfg.keep)
        if dup.any():
            df = df[~dup]
        log("drop_duplicates", f"Removed {int(dup.sum())} duplicate row(s) (keep={cfg.keep}).", rows=int(dup.sum()))

    # 7. outliers
    oc = cfg.outliers
    if oc.action != "none":
        cols = [
            c
            for c in (oc.columns or list(df.columns))
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
        flagged = pd.Series(False, index=df.index)
        cells = 0
        for c in cols:
            m = outlier_lib.mask(df[c], oc.method, oc.threshold)
            b = outlier_lib.bounds(df[c], oc.method, oc.threshold)
            if not m.any() or b is None:
                continue
            cells += int(m.sum())
            if oc.action == "remove":
                flagged |= m
            elif oc.action == "cap":
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64").clip(b[0], b[1])
            else:
                df[c] = df[c].mask(m)
        if oc.action == "remove":
            df = df[~flagged]
        threshold = oc.threshold or outlier_lib.DEFAULT_THRESHOLD[oc.method]
        verb = {"remove": "Removed rows with", "cap": "Capped", "set_null": "Set to missing"}[oc.action]
        log(
            "outliers",
            f"{verb} {cells} outlier value(s) ({oc.method}, threshold {threshold}) in {len(cols)} column(s).",
            rows=int(flagged.sum()) if oc.action == "remove" else 0,
            cells=cells,
        )

    # 8. missing values
    drop_mask = pd.Series(False, index=df.index)
    imputed = 0
    for c in list(df.columns):
        rule = cfg.missing_rules.get(c, cfg.missing_default)
        if rule.strategy == "none" or not df[c].isna().any():
            continue
        s = df[c]
        n_missing = int(s.isna().sum())
        if rule.strategy == "drop_rows":
            drop_mask |= s.isna()
            continue
        if rule.strategy in ("mean", "median"):
            if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                continue  # default rule silently skips non-numeric columns
            s = s.astype("float64")
            fill = s.mean() if rule.strategy == "mean" else s.median()
        elif rule.strategy == "mode":
            modes = s.dropna().mode()
            fill = modes.iloc[0] if len(modes) else np.nan
        else:  # constant
            fill = _typed_constant(rule.value, s)
        if pd.isna(fill):
            warnings.append(f"Column '{c}' has no values to compute '{rule.strategy}' from; left unchanged.")
            continue
        df[c] = s.fillna(fill)
        imputed += n_missing
        log("impute", f"Filled {n_missing} missing value(s) in '{c}' using {rule.strategy}.", cells=n_missing)
    if drop_mask.any():
        log(
            "drop_rows_missing",
            f"Removed {int(drop_mask.sum())} row(s) with missing values in selected columns.",
            rows=int(drop_mask.sum()),
        )
        df = df[~drop_mask]

    return df.reset_index(drop=True), ops, warnings


def _typed_constant(value, series: pd.Series):
    try:
        if pd.api.types.is_bool_dtype(series):
            return str(value).strip().lower() in ("true", "1", "yes")
        if pd.api.types.is_numeric_dtype(series):
            return float(value)
        if pd.api.types.is_datetime64_any_dtype(series):
            return pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise BadRequestError(f"Constant {value!r} does not fit the column type.") from exc
    return str(value)


# ------------------------------------------------------------------- the service
def _condensed(rep: dict) -> dict:
    keys = (
        "rows",
        "columns",
        "missing_cells",
        "missing_pct",
        "duplicate_rows",
        "outlier_cells",
        "score",
        "grade",
        "components",
    )
    return {k: rep[k] for k in keys}


def _frame_hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256(json.dumps([[str(c), str(df[c].dtype)] for c in df.columns]).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


class CleaningService:
    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.store = DataStore(settings, db)

    def _full_frame(self, ctx: DatasetContext) -> pd.DataFrame:
        return self.store.load_frame(ctx, max_rows=self.settings.max_rows)  # cleaning never samples

    # ---------------------------------------------------------------- quality
    def quality(self, dataset_id: str, owner_id: str, source: str = "auto") -> dict:
        ctx = self.store.context(dataset_id, owner_id, source)
        df = self.store.load_frame(ctx)
        report = q.quality_report(df, ctx.columns)
        return {**report, "dataset_id": dataset_id, "source": ctx.source}

    def suggestions(self, dataset_id: str, owner_id: str) -> dict:
        """A recommended configuration derived from the original data's quality report."""
        ctx = self.store.context(dataset_id, owner_id, "original")
        df = self.store.load_frame(ctx)
        rep = q.quality_report(df, ctx.columns)
        conv = {
            t["column"]: ("numeric" if t["suggested_type"] == "numeric" else t["suggested_type"])
            for t in rep["type_issues"]
        }
        rules: dict = {}
        for c in rep["column_quality"]:
            if 0 < c["missing_pct"] <= 30:
                t = _TYPE_AFTER.get(conv.get(c["column"], ""), c["type"])
                rules[c["column"]] = {"strategy": "median" if t == "numeric" else "mode"}
        cfg = {
            "trim_whitespace": True,
            "placeholders_to_null": bool(rep["placeholders"]),
            "type_conversions": conv,
            "normalize_categories": bool(rep["category_issues"]),
            "normalize_columns": [c["column"] for c in rep["category_issues"]] or None,
            "drop_duplicates": rep["duplicate_rows"] > 0,
            "missing_rules": rules,
        }
        reasons = []
        if conv:
            reasons.append(f"{len(conv)} column(s) look like numbers/dates/booleans stored as text")
        if rep["duplicate_rows"]:
            reasons.append(f"{rep['duplicate_rows']} duplicate row(s)")
        if rep["placeholders"]:
            reasons.append("placeholder values such as 'N/A' or '?'")
        if rep["category_issues"]:
            reasons.append("inconsistent category spellings")
        if rules:
            reasons.append("missing values (median for numbers, most frequent value for text)")
        return {"config": CleaningConfig(**cfg).model_dump(), "reasons": reasons}

    # ------------------------------------------------------------- run / apply
    def _run(
        self, dataset_id: str, owner_id: str, cfg: CleaningConfig
    ) -> tuple[CleaningOutcome, pd.DataFrame, DatasetContext, list[dict]]:
        ctx = self.store.context(dataset_id, owner_id, "original")
        raw = self._full_frame(ctx)
        cleaned, ops, warnings = apply_config(raw, ctx.columns, cfg)
        if len(cleaned) == 0 or cleaned.shape[1] == 0:
            raise BadRequestError(
                "This configuration would remove every row or column. Relax the settings and try again."
            )

        originals = {c.name: c.original_name for c in ctx.columns}
        profiles = describe_frame(cleaned, originals)
        meta_after = [
            ColumnMeta(
                name=p.name,
                original_name=p.original_name,
                detected_type=p.detected_type.value,
                dtype=p.dtype,
                position=p.position,
                n_missing=p.n_missing,
                n_unique=p.n_unique,
                sample_values=tuple(p.sample_values),
            )
            for p in profiles
        ]
        before, after = q.quality_report(raw, ctx.columns), q.quality_report(cleaned, meta_after)

        meta_before = {c.name: c for c in ctx.columns}
        changes = []
        for name in raw.columns:
            if name in cleaned.columns:
                changes.append(
                    {
                        "column": originals[name],
                        "name": name,
                        "status": "kept",
                        "type_before": meta_before[name].detected_type,
                        "type_after": next(m.detected_type for m in meta_after if m.name == name),
                        "missing_before": int(raw[name].isna().sum()),
                        "missing_after": int(cleaned[name].isna().sum()),
                    }
                )
            else:
                changes.append(
                    {
                        "column": originals[name],
                        "name": name,
                        "status": "dropped",
                        "type_before": meta_before[name].detected_type,
                        "type_after": None,
                        "missing_before": int(raw[name].isna().sum()),
                        "missing_after": None,
                    }
                )

        head = cleaned.head(10)
        sample = {
            "columns": [originals.get(c, c) for c in head.columns],
            "rows": [[json_safe(v) for v in row] for row in head.itertuples(index=False)],
        }
        cfg_dict = cfg.model_dump()
        outcome = CleaningOutcome(
            config=cfg_dict,
            config_hash=hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode()).hexdigest(),
            operations=ops,
            warnings=warnings,
            before=_condensed(before),
            after=_condensed(after),
            quality_before=before["score"],
            quality_after=after["score"],
            rows_removed=len(raw) - len(cleaned),
            column_changes=changes,
            result_hash=_frame_hash(cleaned),
            sample_after=sample,
        )
        return outcome, cleaned, ctx, [p.__dict__ | {"detected_type": p.detected_type.value} for p in profiles]

    def preview(self, dataset_id: str, owner_id: str, cfg: CleaningConfig) -> CleaningOutcome:
        outcome, *_ = self._run(dataset_id, owner_id, cfg)
        return outcome

    def apply(self, dataset_id: str, owner_id: str, cfg: CleaningConfig) -> CleaningOutcome:
        outcome, cleaned, ctx, profiles = self._run(dataset_id, owner_id, cfg)
        table = f"dc_{uuid.uuid4().hex[:12]}"
        self.store.write_table(cleaned, table)
        run_id = str(uuid.uuid4())
        try:
            with self.db.session() as session:
                ds = session.get(Dataset, dataset_id)
                old_table = ds.cleaned_table
                for old in session.scalars(
                    select(CleaningRun).where(CleaningRun.dataset_id == dataset_id, CleaningRun.is_active)
                ):
                    old.is_active = False
                session.add(
                    CleaningRun(
                        id=run_id,
                        dataset_id=dataset_id,
                        config=outcome.config,
                        config_hash=outcome.config_hash,
                        operations=outcome.operations,
                        before={**outcome.before, "rows": ctx.row_count},
                        after=outcome.after,
                        quality_before=outcome.quality_before,
                        quality_after=outcome.quality_after,
                        columns=[
                            {
                                k: v
                                for k, v in p.items()
                                if k
                                in (
                                    "name",
                                    "original_name",
                                    "detected_type",
                                    "dtype",
                                    "position",
                                    "n_missing",
                                    "n_unique",
                                    "sample_values",
                                )
                            }
                            for p in profiles
                        ],
                        row_count=len(cleaned),
                        is_active=True,
                    )
                )
                ds.cleaned_table, ds.cleaned_run_id = table, run_id
                session.commit()
        except Exception:
            self.store.drop_table(table)
            raise
        if old_table:
            self.store.drop_table(old_table)
        logger.info("Applied cleaning run=%s dataset=%s rows %d->%d", run_id, dataset_id, ctx.row_count, len(cleaned))
        return outcome.model_copy(update={"run_id": run_id, "applied": True})

    # ----------------------------------------------------------------- history
    def history(self, dataset_id: str, owner_id: str) -> list[CleaningRunSummary]:
        self.store.context(dataset_id, owner_id, "original")  # ownership check
        with self.db.session() as session:
            runs = session.scalars(
                select(CleaningRun).where(CleaningRun.dataset_id == dataset_id).order_by(CleaningRun.created_at.desc())
            ).all()
            return [
                CleaningRunSummary(
                    id=r.id,
                    created_at=r.created_at.isoformat(),
                    is_active=r.is_active,
                    config=r.config,
                    config_hash=r.config_hash,
                    operations=r.operations,
                    quality_before=r.quality_before,
                    quality_after=r.quality_after,
                    rows_before=r.before.get("rows", 0),
                    rows_after=r.row_count,
                )
                for r in runs
            ]

    def reset(self, dataset_id: str, owner_id: str) -> None:
        """Drop the cleaned version; analysis falls back to the (untouched) original. History is kept."""
        self.store.context(dataset_id, owner_id, "original")
        with self.db.session() as session:
            ds = session.get(Dataset, dataset_id)
            old = ds.cleaned_table
            for run in session.scalars(
                select(CleaningRun).where(CleaningRun.dataset_id == dataset_id, CleaningRun.is_active)
            ):
                run.is_active = False
            ds.cleaned_table = ds.cleaned_run_id = None
            session.commit()
        if old:
            self.store.drop_table(old)
