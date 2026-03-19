"""
ingest.py — Data Pipeline

Loads documents from a folder, chunks them, embeds with an open-source
model (all-MiniLM-L6-v2), and persists vectors to a local ChromaDB store.

Usage:
    python ingest.py --source ./docs
"""

import argparse
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------------------------------------------------------------------
# Config — tweak these to experiment
# ---------------------------------------------------------------------------
CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384-dim, runs locally, no API key
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Map file extensions to the right LangChain loader
LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
}


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------
def load_documents(source_dir: str):
    """Walk the source directory and load every supported file."""
    docs = []
    source_path = Path(source_dir)

    if not source_path.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    for file_path in source_path.rglob("*"):
        ext = file_path.suffix.lower()
        if ext in LOADERS:
            loader = LOADERS[ext](str(file_path))
            loaded = loader.load()
            # Tag each page/section with its filename for later citation
            for doc in loaded:
                doc.metadata["source"] = file_path.name
            docs.extend(loaded)
            print(f"  Loaded: {file_path.name} ({len(loaded)} page(s))")

    return docs


def chunk_documents(docs):
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def create_vector_store(chunks):
    """Embed every chunk and store the vectors in ChromaDB."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vector_store


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def ingest(source_dir: str):
    """Run the full ingestion pipeline and return the vector store."""
    print(f"\n--- Loading documents from: {source_dir}")
    docs = load_documents(source_dir)

    if not docs:
        print("No supported documents found (.pdf, .docx, .txt)")
        return None

    print(f"\n--- Chunking {len(docs)} document section(s)...")
    chunks = chunk_documents(docs)
    print(f"    Created {len(chunks)} chunks  "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    print(f"\n--- Embedding with {EMBEDDING_MODEL} (local, no API key)...")
    vector_store = create_vector_store(chunks)
    print(f"    Stored {len(chunks)} vectors in {CHROMA_DIR}")

    print("\n--- Ingestion complete!\n")
    return vector_store


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--source", default="./docs", help="Source documents directory")
    args = parser.parse_args()
    ingest(args.source)
