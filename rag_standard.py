"""
rag_standard.py — Standard RAG Chain

Single-pass retrieval QA:  retrieve --> prompt --> LLM --> respond.
Minimal latency, no agent loop.
"""

import os
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = lambda: None  # secrets come from Doppler

from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using
the provided context from the user's documents. Be concise and accurate.
If the context doesn't contain the answer, say so — don't make things up.

Context:
{context}"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _format_docs(docs):
    """Join retrieved documents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def _get_retriever():
    """Load the ChromaDB vector store and return a retriever."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    return vector_store.as_retriever(search_kwargs={"k": 4})


def _get_llm(streaming: bool = False):
    """Create a Claude LLM instance."""
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0.3,
        max_tokens=1024,
        streaming=streaming,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def get_chain(streaming: bool = False):
    """Build an LCEL chain: retriever | prompt | LLM | parser.

    When streaming=True the chain's .stream() method yields tokens
    one at a time — perfect for Streamlit's st.write_stream.
    """
    retriever = _get_retriever()
    llm = _get_llm(streaming=streaming)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def query(question: str) -> dict:
    """Run a question through the chain and return answer + sources."""
    chain, retriever = get_chain()

    # Retrieve docs separately so we can cite them
    source_docs = retriever.invoke(question)
    answer = chain.invoke(question)

    return {
        "answer": answer,
        "sources": list({doc.metadata.get("source", "unknown")
                         for doc in source_docs}),
    }
