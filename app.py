"""Run with: streamlit run app.py"""

import streamlit as st

from finqa import Index, answer, load_segments

st.set_page_config(page_title="FINQA", layout="centered")
st.title("Ask HDFC Bank's annual reports")
st.write("Covers FY2023-24 and FY2024-25. Every answer quotes the report it came from.")


@st.cache_resource(show_spinner="Indexing the reports")
def get_index() -> Index:
    return Index(load_segments())


question = st.text_input("Your question", "What was the gross NPA ratio in FY2024-25?")
if question:
    result = answer(get_index(), question)
    (st.success if result.answered else st.warning)(result.text)
    if result.answered:
        for hit in result.evidence:
            s = hit.segment
            with st.expander(f"FY20{s.year - 1}-{s.year}, passage {s.id.split(':')[1]}"):
                st.write(s.text)
