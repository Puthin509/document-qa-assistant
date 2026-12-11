"""Streamlit chat interface for the local document assistant."""

import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.rag import config
from src.rag.embedder import load_embedding_model
from src.rag.llm import LLMUnavailableError
from src.rag.pipeline import EmptyVectorStoreError, ask
from src.rag.vector_store import count, get_collection, indexed_sources


@st.cache_resource
def cached_embedding_model() -> Any:
    """Keep the embedding model alive between Streamlit reruns."""
    return load_embedding_model()


@st.cache_resource
def cached_vector_store() -> Any:
    """Keep the local Chroma collection connection alive between reruns."""
    return get_collection()


def _show_sources(sources: list[dict[str, Any]]) -> None:
    """Display the evidence chunks for one answer."""
    with st.expander(f"Sources ({len(sources)})"):
        if not sources:
            st.write("No matching source chunks were retrieved.")
        for source in sources:
            with st.container(border=True):
                st.markdown(f"**{source['source']}**")
                page_text = f" · Page {source['page']}" if source.get("page") else ""
                st.caption(f"Similarity: {source['score']:.3f}{page_text}")
                st.markdown("**Relevant excerpt**")
                st.write(str(source["text"])[: config.SOURCE_SNIPPET_LENGTH])


def main() -> None:
    """Render the chat and local index status."""
    st.set_page_config(page_title="Document Q&A Assistant", page_icon=None)
    st.title("Document Q&A Assistant")
    st.write("Ask questions about the indexed Indian space exploration documents.")
    st.caption("Each question is answered independently from the documents; chat history is not used as context.")

    st.session_state.setdefault("messages", [])
    with st.sidebar:
        st.subheader("Settings")
        st.write(f"Local model: **{config.OLLAMA_MODEL}**")
        top_k = st.slider(
            "Retrieved chunks (top-k)",
            min_value=config.SIDEBAR_TOP_K_MIN,
            max_value=config.SIDEBAR_TOP_K_MAX,
            value=config.SIDEBAR_TOP_K_DEFAULT,
        )
        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

        try:
            cached_vector_store()
            indexed_count = count()
            st.metric("Indexed chunks", indexed_count)
            st.markdown("**Indexed documents**")
            sources = indexed_sources()
            if sources:
                cached_embedding_model()
                for source in sources:
                    st.write(f"- {source}")
            else:
                st.error("The document index is empty. Run `python scripts/ingest.py` to add documents.")
        except Exception as error:
            st.error(f"Could not open the local document index: {error}")
            return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                with st.container(border=True):
                    st.markdown(message["content"])
            else:
                st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                _show_sources(message["sources"])

    question = st.chat_input("Ask a question about the documents")
    if question is None:
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the indexed documents..."):
                response = ask(question, top_k=top_k)
            with st.container(border=True):
                st.caption("Answer")
                answer = str(response["answer"])
                st.markdown(answer)
            sources = response["sources"]
            _show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except (LLMUnavailableError, EmptyVectorStoreError, ValueError) as error:
            st.error(str(error))


if __name__ == "__main__":
    main()
