"""Suggest free datasets based on a pasted Reddit link/quote, and a quick
way to import any direct dataset URL.
"""

from __future__ import annotations

import streamlit as st

from datalens.discovery import discover
from datalens.loading import load_dataframe_from_url

st.set_page_config(page_title="Discover Data — DataLens", page_icon="🧭", layout="wide")
st.title("🧭 Discover Data")
st.caption(
    "DataLens can't read your browser history — no server-side app can. "
    "Paste a Reddit link, a quote from a thread, or both, and it'll suggest free datasets related to what you read."
)

raw_input = st.text_area(
    "What did you read?",
    placeholder="e.g. a reddit.com/r/... link, or just: \"saw a thread about Hurricane Dolly and how models tracked it\"",
    height=100,
)

if st.button("Find datasets", type="primary", use_container_width=True) and raw_input.strip():
    with st.spinner("Reading what you pasted and matching it to free datasets..."):
        st.session_state["discovery_result"] = discover(raw_input)

result = st.session_state.get("discovery_result")

if result is not None:
    if result.fetched_sources:
        with st.expander(f"What I read from {len(result.fetched_sources)} Reddit link(s)", expanded=False):
            for url, text, fetched_live in result.fetched_sources:
                note = "page title" if fetched_live else "guessed from the URL (page wasn't reachable)"
                st.markdown(f"- **{text}** — _{note}_\n  [{url}]({url})")

    if not result.suggestions:
        st.info("No matching datasets yet. Try pasting more of the thread's title or text, or add a topic keyword.")
    else:
        st.subheader(f"{len(result.suggestions)} suggested dataset(s)")
        for entry, matched_tags in result.suggestions:
            with st.container(border=True):
                st.markdown(f"**{entry.name}**")
                st.caption(entry.description)
                st.caption(f"Matched on: {', '.join(matched_tags)}")
                col1, col2 = st.columns([1, 1])
                import_clicked = col1.button("Import this dataset", key=f"import_{entry.name}", use_container_width=True)
                col2.link_button("View source page", entry.source_url, use_container_width=True)

                if import_clicked:
                    with st.spinner(f"Downloading {entry.name}..."):
                        try:
                            df = load_dataframe_from_url(entry.download_url)
                            st.session_state["df"] = df
                            st.session_state["dataset_name"] = entry.name
                            st.success(f"Imported **{entry.name}** — {df.shape[0]:,} rows × {df.shape[1]} columns. Head to Explore / Regression / Classification / Clustering to use it.")
                        except Exception as exc:  # noqa: BLE001 - surface any download/parse error to the user
                            st.error(f"Couldn't import that dataset: {exc}\n\nTry the source page instead: {entry.source_url}")

st.divider()
st.subheader("Or import any direct download link")
url_input = st.text_input("Dataset URL", placeholder="https://example.com/data.csv")
if st.button("Import from URL", use_container_width=True) and url_input.strip():
    with st.spinner("Downloading..."):
        try:
            df = load_dataframe_from_url(url_input.strip())
            st.session_state["df"] = df
            st.session_state["dataset_name"] = url_input.strip().rsplit("/", 1)[-1]
            st.success(f"Imported {df.shape[0]:,} rows × {df.shape[1]} columns. Head to Explore / Regression / Classification / Clustering to use it.")
        except Exception as exc:  # noqa: BLE001 - surface any download/parse error to the user
            st.error(f"Couldn't import that URL: {exc}")
