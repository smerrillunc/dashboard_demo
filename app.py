from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "train.csv"
LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


@st.cache_data(show_spinner=False)
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [column for column in ["id", "comment_text", *LABEL_COLUMNS] if column not in df.columns]
    if missing:
        missing_list = ", ".join(missing)
        raise ValueError(f"Missing expected columns: {missing_list}")

    for column in LABEL_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)

    df["comment_length"] = df["comment_text"].fillna("").str.len()
    return df


def main() -> None:
    st.set_page_config(page_title="Toxic Comment Dashboard", layout="wide")

    st.title("Toxic Comment Dashboard")
    st.caption(f"Dataset: `{DATA_PATH}`")

    if not DATA_PATH.exists():
        st.error(f"Could not find dataset at {DATA_PATH}")
        st.stop()

    try:
        df = load_data(DATA_PATH)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    st.sidebar.header("Filters")
    selected_label = st.sidebar.selectbox("Label", LABEL_COLUMNS, index=0)
    max_examples = st.sidebar.slider("Examples to show", min_value=10, max_value=200, value=25, step=5)
    sort_mode = st.sidebar.selectbox(
        "Order examples by",
        ["Longest comments first", "Shortest comments first", "Original dataset order"],
    )
    text_query = st.sidebar.text_input("Search within comment text", placeholder="optional keyword")

    label_counts = df[LABEL_COLUMNS].sum().sort_values(ascending=False)
    filtered_df = df[df[selected_label] == 1].copy()

    if text_query:
        filtered_df = filtered_df[
            filtered_df["comment_text"].fillna("").str.contains(text_query, case=False, regex=False)
        ]

    if sort_mode == "Longest comments first":
        filtered_df = filtered_df.sort_values("comment_length", ascending=False)
    elif sort_mode == "Shortest comments first":
        filtered_df = filtered_df.sort_values("comment_length", ascending=True)

    total_rows = len(df)
    selected_count = len(filtered_df)
    selected_rate = (selected_count / total_rows) if total_rows else 0.0

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Rows", f"{total_rows:,}")
    metric_col2.metric(f"{selected_label} rows", f"{selected_count:,}")
    metric_col3.metric(f"{selected_label} rate", f"{selected_rate:.2%}")

    st.subheader("Label Distribution")
    st.bar_chart(label_counts)

    st.subheader(f"Examples labeled `{selected_label}`")
    preview_df = filtered_df[["id", "comment_text", "comment_length", *LABEL_COLUMNS]].head(max_examples)

    if preview_df.empty:
        st.warning("No rows match the current filters.")
        return

    st.dataframe(
        preview_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "comment_text": st.column_config.TextColumn("comment_text", width="large"),
            "comment_length": st.column_config.NumberColumn("comment_length", format="%d"),
        },
    )

    st.subheader("Comment Viewer")
    for row in preview_df.itertuples(index=False):
        with st.expander(f"{row.id} | length={row.comment_length}", expanded=False):
            active_labels = [label for label in LABEL_COLUMNS if getattr(row, label) == 1]
            st.write(", ".join(active_labels) if active_labels else "No positive labels")
            st.text(row.comment_text)


if __name__ == "__main__":
    main()
