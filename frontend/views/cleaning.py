import pandas as pd
import streamlit as st

from components import charts, state, theme

ds = state.page(
    "Data cleaning",
    "Find quality problems, preview fixes, and apply them reproducibly. The original upload is never changed.",
    "🧹",
)
c = state.client()
did = ds["id"]
api = f"/api/v1/datasets/{did}"
TYPES = ["numeric", "integer", "datetime", "boolean", "text"]
STRATS = ["none", "drop_rows", "mean", "median", "mode", "constant"]

quality_tab, clean_tab, history_tab = st.tabs(["Quality report", "Clean & compare", "History"])

# ============================================================== quality report
with quality_tab:
    src = st.radio(
        "Analyse",
        ["original", "cleaned"] if ds["has_cleaned"] else ["original"],
        horizontal=True,
        key="q_src",
        format_func=str.title,
    )
    q = state.must(c.get, f"{api}/quality", source=src)
    left, right = st.columns([1, 2])
    with left:
        st.plotly_chart(charts.gauge(q["score"]), use_container_width=True, key="gauge")
        st.markdown(
            theme.pill(
                q["grade"].title(), {"excellent": "good", "good": "good", "fair": "warn", "poor": "bad"}[q["grade"]]
            ),
            unsafe_allow_html=True,
        )
    with right:
        comp = q["components"]
        fig = charts.horizontal_bars(
            [k.title() for k in comp], [round(100 * v, 1) for v in comp.values()], "Score components (0–100)", 250
        )
        fig.update_xaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True, key="components")
        st.caption(
            "Weights: "
            + ", ".join(f"{k} {w:.0%}" for k, w in q["weights"].items())
            + ". Outliers are not necessarily errors, so they weigh least."
        )
    theme.kpi_row(
        [
            {"label": "Rows", "value": f"{q['rows']:,}"},
            {"label": "Missing cells", "value": f"{q['missing_cells']:,}", "sub": f"{q['missing_pct']}% of all cells"},
            {"label": "Duplicate rows", "value": f"{q['duplicate_rows']:,}", "sub": f"{q['duplicate_pct']}% of rows"},
            {"label": "Outlier values (IQR)", "value": f"{q['outlier_cells']:,}"},
        ]
    )
    theme.section("Issues found")
    found = False
    if q["type_issues"]:
        found = True
        st.markdown("**Columns stored as text that look like another type**")
        st.dataframe(
            pd.DataFrame(q["type_issues"]).rename(
                columns={
                    "suggested_type": "looks like",
                    "parse_rate": "parses",
                    "bad_examples": "values that do not parse",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    if q["placeholders"]:
        found = True
        st.markdown("**Placeholder values that probably mean “missing”**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "column": p["column"],
                        "count": p["count"],
                        "tokens": ", ".join(f"{k} ×{v}" for k, v in p["tokens"].items()),
                    }
                    for p in q["placeholders"]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    if q["category_issues"]:
        found = True
        st.markdown("**Inconsistent category spellings**")
        for issue in q["category_issues"]:
            for g in issue["groups"]:
                st.markdown(
                    f"`{issue['column']}`: "
                    + ", ".join(f"“{v['value']}” ({v['count']})" for v in g["variants"])
                    + f" → suggested **“{g['canonical']}”**"
                )
    if q["whitespace"]:
        found = True
        st.markdown(
            "**Leading/trailing whitespace**: " + ", ".join(f"`{w['column']}` ({w['count']})" for w in q["whitespace"])
        )
    flagged = {k: v for k, v in q["outliers"].items() if v["iqr_count"] or v["zscore_count"]}
    if flagged:
        found = True
        st.markdown("**Outliers** (not always errors; decide per column)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "column": k,
                        "IQR outliers": v["iqr_count"],
                        "Z-score outliers (|z|>3)": v["zscore_count"],
                        "lower fence": v["lower_fence"],
                        "upper fence": v["upper_fence"],
                    }
                    for k, v in flagged.items()
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    if not found:
        st.success("No issues detected. Nice and tidy.")
    with st.expander("Per-column quality"):
        st.dataframe(pd.DataFrame(q["column_quality"]), hide_index=True, use_container_width=True)

# ================================================================ clean & compare
with clean_tab:
    suggestion = state.must(c.get, f"{api}/cleaning/suggestions")

    def apply_recommended() -> None:
        cfg = suggestion["config"]
        s = st.session_state
        s["cl_trim"], s["cl_placeholders"] = cfg["trim_whitespace"], cfg["placeholders_to_null"]
        s["cl_dups"] = cfg["drop_duplicates"]
        s["cl_norm"] = cfg["normalize_categories"]
        s["cl_conv_cols"] = list(cfg["type_conversions"])
        for col, target in cfg["type_conversions"].items():
            s[f"cl_conv_{col}"] = target
        s["cl_miss_cols"] = list(cfg["missing_rules"])
        for col, rule in cfg["missing_rules"].items():
            s[f"cl_miss_{col}"] = rule["strategy"]

    top = st.columns([3, 1])
    top[0].markdown(
        "Configure the operations below, **preview** the effect, then **apply**. Operations always run in a fixed order, so the same configuration always gives the same result."
    )
    if suggestion["reasons"]:
        top[0].caption("Recommended because: " + "; ".join(suggestion["reasons"]) + ".")
    top[1].button(
        "✨ Use recommended settings",
        on_click=apply_recommended,
        use_container_width=True,
        disabled=not suggestion["reasons"],
    )

    cols_meta = {col["name"]: col for col in state.must(c.get_dataset, did)["columns"]}
    names = {k: v["original_name"] for k, v in cols_meta.items()}
    text_cols = [k for k, v in cols_meta.items() if v["detected_type"] in ("text", "categorical")]
    num_cols = [k for k, v in cols_meta.items() if v["detected_type"] == "numeric"]

    with st.expander("1 · Text & placeholders", expanded=True):
        a, b = st.columns(2)
        trim = a.checkbox("Trim whitespace (blank strings become missing)", value=True, key="cl_trim")
        placeholders = b.checkbox("Treat placeholders as missing (N/A, ?, unknown, …)", key="cl_placeholders")
    with st.expander("2 · Fix data types"):
        conv_cols = st.multiselect("Columns to convert", list(names), format_func=names.get, key="cl_conv_cols")
        conversions = {}
        for col in conv_cols:
            conversions[col] = st.selectbox(f"{names[col]} →", TYPES, key=f"cl_conv_{col}")
        dayfirst = (
            st.checkbox(
                "Read ambiguous dates as day/month", key="cl_dayfirst", help="Only matters for dates like 03/04/2024"
            )
            if "datetime" in conversions.values()
            else False
        )
    with st.expander("3 · Categories, duplicates & sparse columns"):
        norm = st.checkbox("Merge inconsistent category spellings (case, spacing, punctuation)", key="cl_norm")
        fuzzy = (
            st.slider("Also merge similar spellings (typos), similarity ≥", 0.7, 1.0, 0.9, 0.01, key="cl_fuzzy")
            if norm and st.checkbox("Include fuzzy matching", key="cl_fuzzy_on")
            else None
        )
        a, b = st.columns(2)
        dups = a.checkbox("Remove duplicate rows", key="cl_dups")
        subset = (
            a.multiselect(
                "…considering only these columns (empty = all)", list(names), format_func=names.get, key="cl_dup_subset"
            )
            if dups
            else []
        )
        keep = a.radio("Keep", ["first", "last"], horizontal=True, key="cl_keep") if dups else "first"
        sparse = b.slider("Drop columns with more than this % missing (100 = keep all)", 0, 100, 100, key="cl_sparse")
    with st.expander("4 · Outliers"):
        a, b, c3 = st.columns(3)
        action = a.selectbox(
            "Action",
            ["none", "remove", "cap", "set_null"],
            key="cl_out_action",
            format_func=lambda x: {
                "none": "Leave as is",
                "remove": "Remove rows",
                "cap": "Cap at fences",
                "set_null": "Set to missing",
            }[x],
        )
        method = b.selectbox(
            "Method",
            ["iqr", "zscore"],
            key="cl_out_method",
            format_func=lambda x: "IQR (Tukey fences)" if x == "iqr" else "Z-score",
        )
        default_thr = 1.5 if method == "iqr" else 3.0
        threshold = c3.number_input(
            "Threshold",
            0.5,
            10.0,
            default_thr,
            0.5,
            key=f"cl_out_thr_{method}",
            help="IQR multiplier (default 1.5) or number of standard deviations (default 3)",
        )
        out_cols = (
            st.multiselect("Columns (empty = all numeric)", num_cols, format_func=names.get, key="cl_out_cols")
            if action != "none"
            else []
        )
    with st.expander("5 · Missing values"):
        default_strategy = st.selectbox(
            "Default for all columns",
            ["none", "drop_rows", "median", "mean", "mode"],
            key="cl_miss_default",
            help="Mean/median only apply to numeric columns",
        )
        miss_cols = st.multiselect(
            "Override for specific columns", list(names), format_func=names.get, key="cl_miss_cols"
        )
        rules = {}
        for col in miss_cols:
            strat = st.selectbox(f"{names[col]}", STRATS, key=f"cl_miss_{col}")
            rule = {"strategy": strat}
            if strat == "constant":
                rule["value"] = st.text_input(f"Constant for {names[col]}", key=f"cl_const_{col}")
            rules[col] = rule

    config = {
        "trim_whitespace": trim, "placeholders_to_null": placeholders, "type_conversions": conversions, "dayfirst": dayfirst,
        "normalize_categories": norm, "fuzzy_threshold": fuzzy, "drop_columns_missing_over": None if sparse >= 100 else float(sparse),
        "drop_duplicates": dups, "duplicate_subset": subset or None, "keep": keep,
        "outliers": {"method": method, "threshold": float(threshold), "action": action, "columns": out_cols or None},
        "missing_default": {"strategy": default_strategy}, "missing_rules": rules,
    }  # fmt: skip

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("👁 Preview changes", type="primary", use_container_width=True):
        with st.spinner("Simulating…"):
            ok, out = state.attempt(c.post, f"{api}/cleaning/preview", {"config": config})
        st.session_state["clean_preview"] = out if ok else None
    if b2.button("✅ Apply cleaning", use_container_width=True):
        with st.spinner("Applying…"):
            ok, out = state.attempt(c.post, f"{api}/cleaning/apply", {"config": config})
        if ok:
            st.session_state["clean_preview"] = out
            st.toast("Cleaning applied. Analysis pages now use the cleaned version.", icon="✅")
            st.rerun()

    out = st.session_state.get("clean_preview")
    if out:
        theme.section(
            "Before → after", "Applied" if out.get("applied") else "Preview only: nothing has been changed yet"
        )
        b, a = out["before"], out["after"]
        m = st.columns(4)
        m[0].metric(
            "Quality score", f"{out['quality_after']:.1f}", f"{out['quality_after'] - out['quality_before']:+.1f}"
        )
        m[1].metric("Rows", f"{a['rows']:,}", f"{a['rows'] - b['rows']:+,}")
        m[2].metric(
            "Missing cells",
            f"{a['missing_cells']:,}",
            f"{a['missing_cells'] - b['missing_cells']:+,}",
            delta_color="inverse",
        )
        m[3].metric(
            "Duplicate rows",
            f"{a['duplicate_rows']:,}",
            f"{a['duplicate_rows'] - b['duplicate_rows']:+,}",
            delta_color="inverse",
        )
        for w in out["warnings"]:
            st.warning(w)
        st.markdown("**What happened, in order**")
        st.dataframe(
            pd.DataFrame(out["operations"]).rename(
                columns={"step": "Step", "detail": "Detail", "rows_affected": "Rows", "cells_affected": "Cells"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        with st.expander("Column-level changes"):
            st.dataframe(
                pd.DataFrame(out["column_changes"]).drop(columns=["name"]), hide_index=True, use_container_width=True
            )
        with st.expander("First rows after cleaning"):
            st.dataframe(
                pd.DataFrame(out["sample_after"]["rows"], columns=out["sample_after"]["columns"]),
                hide_index=True,
                use_container_width=True,
            )
        st.caption(
            f"Configuration fingerprint {out['config_hash'][:12]} · result fingerprint {out['result_hash'][:12]} (identical fingerprints mean identical results)."
        )

# ====================================================================== history
with history_tab:
    runs = state.must(c.get, f"{api}/cleaning/history")
    if not runs:
        theme.empty_state(
            "🕘", "No cleaning runs yet", "Apply a configuration on the previous tab and it will appear here."
        )
    else:
        for r in runs:
            kind = "positive" if r["is_active"] else "info"
            theme.card(
                f"<b>{theme.esc(r['created_at'][:19].replace('T', ' '))}</b> "
                + (theme.pill("active", "good") if r["is_active"] else theme.pill("superseded", "gray"))
                + f"<br>Quality {r['quality_before']:.1f} → <b>{r['quality_after']:.1f}</b> · rows {r['rows_before']:,} → {r['rows_after']:,} · config {theme.esc(r['config_hash'][:10])}"
                + "<br><span style='color:#6B7280;font-size:.85rem'>"
                + theme.esc(" · ".join(o["detail"] for o in r["operations"][:4]))
                + "</span>",
                kind,
            )
        if ds["has_cleaned"] and st.button("↩ Discard cleaned version (back to original)"):
            ok, _ = state.attempt(c.post, f"{api}/cleaning/reset")
            if ok:
                st.session_state.pop("clean_preview", None)
                st.rerun()
