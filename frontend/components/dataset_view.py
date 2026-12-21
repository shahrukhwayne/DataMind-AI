"""Schema and preview widgets for a dataset."""

import pandas as pd
import streamlit as st

from components import state, theme

TYPE_ICONS = {"numeric": "🔢", "categorical": "🏷️", "datetime": "📅", "text": "📝", "boolean": "✅"}
PAGE_SIZES = [20, 50, 100]


def schema_frame(dataset: dict) -> pd.DataFrame:
    rows = dataset["row_count"] or 1
    return pd.DataFrame(
        [
            {
                "Column": c["original_name"],
                "Type": f"{TYPE_ICONS.get(c['detected_type'], '')} {c['detected_type']}",
                "Storage": c["dtype"],
                "Missing": c["n_missing"],
                "Missing %": round(100 * c["n_missing"] / rows, 1),
                "Unique": c["n_unique"],
                "Examples": ", ".join(str(v) for v in c["sample_values"]),
            }
            for c in dataset["columns"]
        ]
    )


def preview_frame(preview: dict) -> pd.DataFrame:
    return pd.DataFrame(preview["rows"], columns=[c["original_name"] for c in preview["columns"]])


def render_dataset(dataset_id: str, source: str = "original") -> None:
    c = state.client()
    dataset = state.must(c.get_dataset, dataset_id)
    theme.kpi_row(
        [
            {"label": "Rows", "value": f"{dataset['row_count']:,}"},
            {"label": "Columns", "value": dataset["col_count"]},
            {"label": "File size", "value": state.human_size(dataset["file_size"])},
            {
                "label": "Format",
                "value": dataset["file_type"].upper(),
                "sub": f"Sheet: {dataset['source_sheet']}" if dataset.get("source_sheet") else None,
            },
        ]
    )
    theme.section(
        "Detected schema",
        "Types are detected automatically. Conversion is strict: a column only becomes numeric/date/boolean if every value parses.",
    )
    st.dataframe(schema_frame(dataset), use_container_width=True, hide_index=True)

    theme.section("Data preview")
    left, right = st.columns(2)
    page_size = left.selectbox("Rows per page", PAGE_SIZES, key=f"size_{dataset_id}")
    pages = max(1, -(-dataset["row_count"] // page_size))
    page = right.number_input("Page", min_value=1, max_value=pages, value=1, step=1, key=f"page_{dataset_id}")
    preview = state.must(c.preview, dataset_id, limit=page_size, offset=(page - 1) * page_size, source=source)
    st.dataframe(preview_frame(preview), use_container_width=True, hide_index=True)
    first = (page - 1) * page_size + 1
    st.caption(
        f"Rows {first:,}–{first + len(preview['rows']) - 1:,} of {preview['total_rows']:,} ({preview['source']} version)"
    )
