"""
app.py — Streamlit Interface

A chat UI that lets users:
  - Toggle between Standard RAG and Agentic RAG modes
  - Upload documents on the fly (runs the ingest pipeline)
  - Ask questions against their ingested documents
  - Stream responses in real-time (Standard mode)
  - View chat history within the session

Launch:
    doppler run -- venv\\Scripts\\python.exe -m streamlit run app.py
"""

import os
import tempfile
from pathlib import Path

import streamlit as st
try:
    from dotenv import load_dotenv
    load_dotenv()  # fallback if not using Doppler
except ImportError:
    pass  # python-dotenv not installed; secrets come from Doppler

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🔍",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "mode" not in st.session_state:
    st.session_state.mode = "Standard"

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("RAG Chatbot")
    st.caption("Ask questions about your documents")

    st.divider()

    # Mode toggle
    st.session_state.mode = st.radio(
        "RAG Mode",
        ["Standard", "Agentic"],
        help=(
            "**Standard** — single-pass: retrieve → prompt → respond. Fast.\n\n"
            "**Agentic** — multi-step: the agent plans, uses tools, and "
            "reflects before answering. Slower but handles complex questions."
        ),
    )

    st.divider()

    # Document upload
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Add PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Ingest uploaded files", type="primary"):
        with st.spinner("Ingesting documents..."):
            # Save uploads to a temp directory and run the ingest pipeline
            with tempfile.TemporaryDirectory() as tmp_dir:
                for f in uploaded_files:
                    dest = Path(tmp_dir) / f.name
                    dest.write_bytes(f.getvalue())

                from ingest import ingest
                ingest(tmp_dir)

            st.success(
                f"Ingested {len(uploaded_files)} file(s) into the vector store."
            )

    st.divider()

    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        "**Stack:** Streamlit · LangChain · Claude · ChromaDB · "
        "HuggingFace Embeddings"
    )

# ---------------------------------------------------------------------------
# Check prerequisites
# ---------------------------------------------------------------------------
chroma_exists = Path("./chroma_db").exists()
api_key_set = bool(os.getenv("ANTHROPIC_API_KEY"))

if not api_key_set:
    st.warning(
        "`ANTHROPIC_API_KEY` not found. "
        "Run with Doppler (`doppler run -- venv\\Scripts\\python.exe -m streamlit run app.py`) "
        "or set it in a `.env` file."
    )
    st.stop()

if not chroma_exists:
    st.info(
        "No documents ingested yet. Upload files in the sidebar or run:\n\n"
        "```\npython ingest.py --source ./docs\n```"
    )

# ---------------------------------------------------------------------------
# Display chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- `{s}`")

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if question := st.chat_input("Ask a question about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):
        if st.session_state.mode == "Standard":
            # Standard mode — stream tokens
            from rag_standard import get_chain

            chain, retriever = get_chain(streaming=True)

            # Retrieve sources while streaming the answer
            source_docs = retriever.invoke(question)
            sources = list({
                doc.metadata.get("source", "unknown") for doc in source_docs
            })

            response = st.write_stream(chain.stream(question))

        else:
            # Agentic mode — runs a tool loop, show spinner
            from rag_agentic import query as agent_query

            with st.spinner("Agent is thinking..."):
                result = agent_query(question)

            response = result["answer"]
            sources = result["sources"]
            st.markdown(response)

        # Show sources
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"- `{s}`")

        # Save to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "sources": sources,
        })
