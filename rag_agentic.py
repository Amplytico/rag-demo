"""
rag_agentic.py — Agentic RAG Agent

Initializes a LangChain tool-calling agent with three tools:
  1. VectorStore search  — query the ingested documents
  2. Calculator           — evaluate math expressions
  3. WebSearch (stub)     — placeholder for a live search API

The AgentExecutor runs a Plan -> Act -> Reflect loop, allowing
multi-step reasoning with tool_calls.
"""

import os
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = lambda: None  # secrets come from Doppler

from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Tools — the agent can call these during its reasoning loop
# ---------------------------------------------------------------------------
@tool
def search_documents(query: str) -> str:
    """Search the ingested documents for relevant information.

    Use this tool when the user asks a question that can be answered
    from the uploaded documents.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    results = vector_store.similarity_search(query, k=4)
    if not results:
        return "No relevant documents found."

    formatted = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"[{i}] ({source})\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression and return the result.

    Use this tool for any arithmetic: addition, percentages,
    unit conversions, etc. Input must be a valid Python expression.
    Examples: '2 + 2', '100 * 0.15', '(50 / 3) ** 2'
    """
    # Only allow safe math characters
    allowed = set("0123456789+-*/.() ")
    if not all(ch in allowed for ch in expression):
        return "Error: expression contains invalid characters."
    try:
        result = eval(expression)  # safe — restricted character set
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web for current information.

    NOTE: This is a demo stub. In production, connect a real search
    provider like Tavily or SerpAPI here.
    """
    return (
        f"[Web search stub] No live results for: '{query}'. "
        "In production, plug in Tavily or SerpAPI for real-time web search."
    )


# ---------------------------------------------------------------------------
# Agent setup
# ---------------------------------------------------------------------------
TOOLS = [search_documents, calculator, web_search]

SYSTEM_PROMPT = """You are a helpful research assistant with access to tools.

Your workflow:
1. THINK about what tools you need to answer the question.
2. USE tools to gather information (search documents, calculate, web search).
3. SYNTHESIZE the results into a clear, cited answer.

Always cite which tool or source you used. If no tool is needed, answer directly."""


def get_agent():
    """Build and return the agentic RAG graph (langgraph)."""
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0.3,
        max_tokens=1024,
    )

    agent = create_react_agent(
        model=llm,
        tools=TOOLS,
        prompt=SYSTEM_PROMPT,
    )
    return agent


def query(question: str, chat_history: list | None = None) -> dict:
    """Run a question through the agent and return the final answer."""
    agent = get_agent()

    # Build message list
    messages = list(chat_history or [])
    messages.append(HumanMessage(content=question))

    result = agent.invoke({"messages": messages})

    # Extract the last AI message as the answer
    ai_messages = [m for m in result["messages"] if hasattr(m, "content") and m.type == "ai" and m.content]
    answer = ai_messages[-1].content if ai_messages else "No answer generated."

    return {
        "answer": answer,
        "sources": ["agent (multi-step reasoning)"],
    }
