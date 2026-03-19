# RAG Demo

Demonstration on Agentic vs Standard RAG.

## Our Stack

| Layer | Tool | Details |
|-------|------|---------|
| Interface | Streamlit | Local web UI for chat |
| Orchestration | LangChain | Chains, agents & retrieval |
| LLM | Claude | Via Anthropic API |
| Vector Store | ChromaDB | Local persistent vector DB |
| Embeddings | all-MiniLM-L6-v2 | 384-dim open-source embeddings |
| Language | Python 3.11+ | Core runtime environment |

Each layer is modular — swap any component for your preferred tool (e.g. FAISS instead of Chroma, Llama 3 instead of Claude).

## Prerequisites

1. Install [Python 3.11+](https://python.org)
2. Install [Git](https://git-scm.com)
3. Install [Doppler CLI](https://docs.doppler.com/docs/install-cli)
4. `doppler login`

## Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/amplytico/rag-demo && cd rag-demo

# 2. Create virtual environment
python -m venv venv

# 3. Install dependencies
venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Configure Doppler
doppler setup

# 5. Ingest documents
doppler run -- venv\Scripts\python.exe ingest.py --source ./docs

# 6. Launch the app
doppler run -- venv\Scripts\python.exe -m streamlit run app.py
```

## Code Outline

### `ingest.py` — Data Pipeline
- Load docs from /docs folder (PDF, DOCX, TXT)
- Chunk text using `RecursiveCharacterTextSplitter`
- Embed chunks via all-MiniLM-L6-v2
- Persist vectors to ChromaDB

### `rag_standard.py` — Standard RAG Chain
- Load ChromaDB retriever
- Build RetrievalQA chain with LangChain
- Single-pass: retrieve → prompt → LLM → respond
- Minimal latency, no agent loop

### `rag_agentic.py` — Agentic RAG Agent
- Initialize LangChain Agent with tools
- Tools: VectorStore, Calculator, WebSearch
- Agent runs Plan → Act → Reflect loop
- Multi-step reasoning with `tool_calls`

### `app.py` — Streamlit Interface
- Chat UI with history
- Toggle Standard vs. Agentic mode
- Upload documents live (calls ingest.py)
- Stream responses in real-time
