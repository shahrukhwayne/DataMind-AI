import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts, state, theme

ds = state.page(
    "Machine learning", "Anomaly detection, clustering, regression and classification with honest baselines.", "🧬"
)
c = state.client()
src = state.effective_source(ds)
api = f"/api/v1/datasets/{ds['id']}/ml"
rec = state.must(c.get, f"{api}/recommendations", source=src)
cols = state.must(c.get_dataset, ds["id"])["columns"]
names = {x["name"]: x["original_name"] for x in cols}
nums = [x["name"] for x in cols if x["detected_type"] == "numeric"]


def run(kind: str, body: dict) -> None:
    with st.spinner("Training…"):
        ok, out = state.attempt(c.post, f"{api}/{kind}", {**body, "source": src})
    if ok:
        st.session_state["ml_result"] = out


def download(res: dict) -> None:
    client, path = state.client(), f"{api}/runs/{res['run_id']}/predictions.csv"
    st.download_button(
        "⬇ Download predictions / assignments (CSV)",
        data=lambda: client.download(path)[0],
        file_name=f"{res['kind']}-results.csv",
        mime="text/csv",
        key=f"dl_{res['run_id']}",
    )


def show(res: dict) -> None:
    for w in res.get("warnings", []):
        st.warning(w)
    for n in res.get("notes", []):
        st.caption(f"ℹ️ {n}")
    k = res["kind"]
    if k == "anomaly":
        theme.kpi_row(
            [
                {"label": "Rows analysed", "value": f"{res['rows_analysed']:,}"},
                {"label": "Anomalies", "value": res["n_anomalies"]},
                {"label": "Share", "value": f"{res['anomaly_pct']}%"},
            ]
        )
        if res["top_anomalies"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"row": a["row"], "score": a["score"], "why": "; ".join(a["reasons"]), **a["values"]}
                        for a in res["top_anomalies"]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
    elif k == "clustering":
        theme.kpi_row(
            [
                {"label": "Clusters", "value": res["k"]},
                {"label": "Silhouette", "value": res["silhouette"], "sub": "−1…1, higher = better separated"},
                {"label": "Rows", "value": f"{res['rows_analysed']:,}"},
            ]
        )
        p = res["projection"]
        fig = go.Figure()
        for cl in sorted(set(p["cluster"])):
            idx = [i for i, v in enumerate(p["cluster"]) if v == cl]
            fig.add_scatter(
                x=[p["x"][i] for i in idx],
                y=[p["y"][i] for i in idx],
                mode="markers",
                name=f"Cluster {cl}",
                marker={"size": 7, "opacity": 0.75},
            )
        fig.update_layout(
            title=f"2-D projection (PCA, {sum(p['explained_variance_pct']):.0f}% of variance)",
            xaxis_title="PC1",
            yaxis_title="PC2",
        )
        st.plotly_chart(charts.style(fig, 420), use_container_width=True, key="clusters_fig")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "cluster": x["cluster"],
                        "size": x["size"],
                        "share %": x["share_pct"],
                        "profile": x["description"],
                        **x["means"],
                    }
                    for x in res["profiles"]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        m = res["metrics"]
        if k == "regression":
            theme.kpi_row([{"label": "R² (test)", "value": m["r2"]}, {"label": "MAE", "value": theme.fmt_value(m["mae"]), "sub": f"baseline {theme.fmt_value(m['baseline_mae'])}"},
                           {"label": "RMSE", "value": theme.fmt_value(m["rmse"])}, {"label": "Error vs baseline", "value": f"{-m['mae_improvement_pct']:+.0f}%" if m["mae_improvement_pct"] is not None else "—"}])  # fmt: skip
        else:
            theme.kpi_row([{"label": "Accuracy", "value": m["accuracy"], "sub": f"baseline {m['baseline_accuracy']} (always '{m['baseline_class']}')"}, {"label": "Balanced accuracy", "value": m["balanced_accuracy"]}, {"label": "Macro F1", "value": m["macro_f1"]}])  # fmt: skip
            cm = go.Figure(
                go.Heatmap(
                    z=res["confusion_matrix"],
                    x=res["classes"],
                    y=res["classes"],
                    colorscale="Blues",
                    texttemplate="%{z}",
                )
            )
            cm.update_layout(title="Confusion matrix (test set)", xaxis_title="predicted", yaxis_title="actual")
            cm.update_yaxes(autorange="reversed")
            st.plotly_chart(charts.style(cm, 360), use_container_width=True, key="cm_fig")
        st.caption(
            f"Model: **{res['model']}** · {res['model_selection']} · train {res['n_train']:,} / test {res['n_test']:,}"
        )
        imp = res["feature_importance"][:12]
        st.plotly_chart(
            charts.horizontal_bars(
                [i["original_name"] for i in imp],
                [i["share_pct"] for i in imp],
                "Feature importance (% share, permutation on test set)",
            ),
            use_container_width=True,
            key="imp_fig",
        )
        if k == "regression":
            try:
                df = pd.read_csv(io.BytesIO(c.download(f"{api}/runs/{res['run_id']}/predictions.csv")[0]))
                t = df[df.split == "test"]
                fig = go.Figure(go.Scatter(x=t["actual"], y=t["predicted"], mode="markers", marker={"opacity": 0.65}))
                lo, hi = float(t[["actual", "predicted"]].min().min()), float(t[["actual", "predicted"]].max().max())
                fig.add_scatter(
                    x=[lo, hi], y=[lo, hi], mode="lines", line={"dash": "dash", "color": "#111827"}, name="perfect"
                )
                fig.update_layout(
                    title="Actual vs predicted (test set)",
                    xaxis_title="actual",
                    yaxis_title="predicted",
                    showlegend=False,
                )
                st.plotly_chart(charts.style(fig, 380), use_container_width=True, key="avp_fig")
            except Exception as exc:  # noqa: BLE001 - the chart is optional
                st.caption(f"Actual-vs-predicted chart unavailable: {exc}")
    download(res)


tabs = st.tabs(["Anomalies", "Clusters", "Regression", "Classification", "Past runs"])
with tabs[0]:
    if not rec["anomaly"]["available"]:
        st.info(f"Not available: {rec['anomaly']['reason']}")
    else:
        cc = st.multiselect("Numeric columns (empty = all)", nums, format_func=names.get, key="an_cols")
        cont = st.slider("Expected share of anomalies", 0.005, 0.2, 0.05, 0.005, key="an_cont")
        st.button(
            "Detect anomalies",
            type="primary",
            on_click=run,
            args=("anomalies", {"columns": cc or None, "contamination": cont}),
            key="an_go",
        )
with tabs[1]:
    if not rec["clustering"]["available"]:
        st.info(f"Not available: {rec['clustering']['reason']}")
    else:
        cc = st.multiselect("Numeric columns (empty = all)", nums, format_func=names.get, key="cl_cols2")
        auto = st.checkbox("Choose number of clusters automatically", True, key="cl_auto")
        k = None if auto else st.slider("Clusters", 2, 12, 3, key="cl_k")
        st.button(
            "Find clusters",
            type="primary",
            on_click=run,
            args=("clusters", {"columns": cc or None, "k": k}),
            key="cl_go",
        )
for tab, kind in ((tabs[2], "regression"), (tabs[3], "classification")):
    with tab:
        targets = rec[kind]["targets"]
        if not rec[kind]["available"]:
            st.info("Not available for this dataset (needs enough rows and a suitable target column).")
            continue
        t = st.selectbox("Target to predict", targets, format_func=names.get, key=f"{kind}_t")
        feats = st.multiselect(
            "Features (empty = all other columns)", [x for x in names if x != t], format_func=names.get, key=f"{kind}_f"
        )
        a, b = st.columns(2)
        model = a.selectbox(
            "Model",
            ["auto", "linear", "forest"],
            key=f"{kind}_m",
            help="auto = chosen by cross-validation on the training data",
        )
        ts = b.slider("Test share", 0.1, 0.5, 0.2, 0.05, key=f"{kind}_ts")
        st.button(
            f"Train {kind} model",
            type="primary",
            on_click=run,
            args=(kind, {"target": t, "features": feats or None, "model": model, "test_size": ts}),
            key=f"{kind}_go",
        )
with tabs[4]:
    runs = state.must(c.get, f"{api}/runs")
    if not runs:
        st.caption("No runs yet.")
    for r in runs[:10]:
        if st.button(
            f"{r['created_at'][:16].replace('T', ' ')} · {r['kind']} · {r['headline']}", key=f"past_{r['run_id']}"
        ):
            st.session_state["ml_result"] = state.must(c.get, f"{api}/runs/{r['run_id']}")

if st.session_state.get("ml_result"):
    st.divider()
    show(st.session_state["ml_result"])
