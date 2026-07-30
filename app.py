import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.embedder import get_embedder          # noqa: E402
from src.retriever import Retriever            # noqa: E402
from src.vectorstore import ChromaStore        # noqa: E402
from src.generator import generate_answer      # noqa: E402

st.set_page_config(page_title="NovaCart Ops Assistant", page_icon="📦", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model and vector store…")
def load_retriever():
    """Built once per server process and cached — embedding model + Chroma
    connection are expensive to set up, so don't redo it on every rerun."""
    return Retriever(embedder=get_embedder(), store=ChromaStore())


if "history" not in st.session_state:
    st.session_state.history = []  # list of {query, answer, sources}

with st.sidebar:
    st.markdown("### Settings")
    n_results = st.slider("Chunks to retrieve", min_value=1, max_value=15, value=5)
    st.markdown("**Optional metadata filter**")
    filter_key = st.text_input("Field (e.g. warehouse_id)", value="")
    filter_value = st.text_input("Value (e.g. WH-01)", value="")

    try:
        retriever = load_retriever()
        st.success(f"Vector store ready — {retriever.store.count()} chunks indexed")
    except Exception as e:
        st.error(f"Failed to load pipeline: {e}")
        st.stop()

    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

st.title("📦 NovaCart Ops Assistant")
st.caption(
    "Ask about orders, refunds, shipments, support tickets, supplier reports, "
    "or policy. Answers are grounded only in indexed documents."
)

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["query"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["sources"]:
            with st.expander(f"Sources ({len(turn['sources'])})"):
                for s in turn["sources"]:
                    dist = s.get("distance")
                    dist_str = f" · distance={dist:.3f}" if dist is not None else ""
                    st.markdown(
                        f"**[{s['ref']}]** `{s['id']}` — "
                        f"{s.get('source_type', 'unknown')} · {s.get('source_file', '')}{dist_str}"
                    )

query = st.chat_input("Ask a question…")
if query:
    with st.chat_message("user"):
        st.write(query)

    filters = {filter_key: filter_value} if filter_key and filter_value else None

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            try:
                chunks = retriever.retrieve(query, n_results=n_results, where=filters)
                result = generate_answer(query, chunks)
                answer, sources = result["answer"], result["sources"]
            except Exception as e:
                answer, sources = f"Request failed: {e}", []

        st.write(answer)
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for s in sources:
                    dist = s.get("distance")
                    dist_str = f" · distance={dist:.3f}" if dist is not None else ""
                    st.markdown(
                        f"**[{s['ref']}]** `{s['id']}` — "
                        f"{s.get('source_type', 'unknown')} · {s.get('source_file', '')}{dist_str}"
                    )

    st.session_state.history.append({"query": query, "answer": answer, "sources": sources})
