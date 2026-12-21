import streamlit as st

from components import state, theme

ds = state.page("Reports & exports", "Download cleaned data, Excel workbooks and a PDF analytical report.", "📦")
src = state.effective_source(ds)
api = f"/api/v1/datasets/{ds['id']}"
client = state.client()  # captured now: deferred downloads run on another thread and cannot read session state
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
st.caption(
    f"Exports use the **{src if src != 'auto' else ('cleaned' if ds['has_cleaned'] else 'original')}** version of the data."
)


def dl(label: str, path: str, filename: str, mime: str, **params) -> None:
    st.download_button(
        label,
        data=lambda: client.download(path, **params)[0],
        file_name=filename,
        mime=mime,
        use_container_width=True,
        key=f"dl_{filename}",
    )


a, b = st.columns(2)
with a:
    theme.card(
        "<b>📄 PDF analytical report</b><br>KPIs, charts, data quality, EDA findings, insights and a reproducibility footer."
    )
    dl("Generate PDF report", f"{api}/report/pdf", "report.pdf", "application/pdf", source=src)
    theme.card(
        "<b>📊 Excel workbook</b><br>Data, schema, quality score, cleaning history and insights on separate sheets."
    )
    dl("Download Excel workbook", f"{api}/export/xlsx", "workbook.xlsx", XLSX, source=src)
with b:
    theme.card(
        "<b>🧾 CSV (cleaned or original)</b><br>Text cells that start with = + - @ are defused so spreadsheets cannot run them as formulas."
    )
    safe = st.checkbox("Defuse formula-like text (recommended)", True, key="csv_safe")
    dl("Download CSV", f"{api}/export/csv", "data.csv", "text/csv", source=src, safe=str(safe).lower())
    theme.card("<b>🔭 EDA results (Excel)</b><br>Statistics, correlations, histograms and the automatic findings.")
    dl("Download EDA workbook", f"{api}/report/eda.xlsx", "eda.xlsx", XLSX, source=src)
st.caption(
    "Chart images: use the camera icon on any chart (Dashboard → Chart builder). ML predictions and insight Markdown are downloadable on their own pages."
)
