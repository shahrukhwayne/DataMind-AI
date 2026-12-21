import pandas as pd
import streamlit as st

from components import state, theme
from components.dataset_view import render_dataset

state.page(
    "Datasets",
    "Upload, inspect and manage your data. Your original files are never modified.",
    "🗂️",
    needs_dataset=False,
)
c = state.client()

theme.section(
    "Upload a file",
    "CSV or Excel (.xlsx). Files are validated, stored under generated names, and loaded into a SQL table.",
)
uploaded = st.file_uploader(
    "Choose a CSV or Excel file", type=["csv", "xlsx"], key="uploader", label_visibility="collapsed"
)
if uploaded is not None and st.button("Upload & analyse", type="primary"):
    with st.spinner("Uploading and detecting schema…"):
        ok, result = state.attempt(c.upload, uploaded.name, uploaded.getvalue())
    if ok:
        st.session_state["upload_warnings"] = result["warnings"]
        state.select_dataset(result["dataset"]["id"])
        st.toast(f"Uploaded “{result['dataset']['original_filename']}”", icon="✅")
        st.rerun()

for warning in st.session_state.pop("upload_warnings", []):
    st.warning(warning)

datasets = state.must(c.list_datasets)
if not datasets:
    theme.empty_state(
        "📂", "No datasets yet", "Drop a CSV or Excel file above. Try the files in the sample_data folder."
    )
    st.stop()

theme.section("Your library")
library = pd.DataFrame(
    [
        {"Name": d["name"], "Rows": d["row_count"], "Columns": d["col_count"], "Size": state.human_size(d["file_size"]), "Format": d["file_type"].upper(),
         "Cleaned": "✅" if d["has_cleaned"] else "—", "Uploaded": d["created_at"][:10]}
        for d in datasets
    ]
)  # fmt: skip
st.caption("Select a row to make it the active dataset.")
event = st.dataframe(
    library,
    use_container_width=True,
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    key="library_table",
)
if event.selection.rows:
    chosen = datasets[event.selection.rows[0]]["id"]
    if chosen != st.session_state.get("dataset_id"):
        state.select_dataset(chosen)
        st.rerun()

active = st.session_state.get("dataset_id") or datasets[0]["id"]
if active not in [d["id"] for d in datasets]:
    active = datasets[0]["id"]
theme.section("Active dataset")
render_dataset(active, "original")

with st.expander("Danger zone"):
    st.caption("Deleting removes the dataset, its cleaned version, conversations, ML runs and insights permanently.")
    confirm = st.checkbox("I want to permanently delete this dataset", key=f"confirm_{active}")
    if st.button("Delete dataset", disabled=not confirm, type="secondary"):
        ok, _ = state.attempt(c.delete_dataset, active)
        if ok:
            st.session_state.pop("dataset_id", None)
            st.rerun()
