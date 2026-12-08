# Autonomous Conversational Agent (LangGraph + RAG + Persistent Memory)

A stateful conversational AI agent built with **LangGraph**, **LangChain**, **Ollama**, **Tavily Web Search**, **SQLite**, and **ChromaDB**. The agent combines multi-turn conversational context, cross-session long-term user memory, retrieval-augmented generation (RAG) over local documents, conditional web search, and multi-layer prompt injection safeguards.

---

## Key Features

- **Stateful Graph Orchestration (LangGraph):** Modular execution pipeline (`load_memory` -> `retrieve` -> `classifier` -> conditional `web_search` -> `model` -> `save_memory`).
- **Retrieval-Augmented Generation (RAG):** Recursively ingests `.txt` documents, splits them into overlapping chunks, generates dense embeddings (`nomic-embed-text`), and retrieves relevant context from a persistent **ChromaDB** vector store with inline file citations.
- **Dual-Layer Persistent Memory (SQLite):**
  - **Short-Term Memory (`SqliteSaver`):** Maintains per-session conversation history across process restarts.
  - **Long-Term Memory (`SqliteStore`):** Automatically extracts, deduplicates, and updates durable user facts across different sessions.
- **Conditional Web Search (Tavily):** An LLM-based query classifier routes requests requiring up-to-date or external information to the Tavily Search API and appends verified source URLs automatically.
- **Security & Prompt Injection Safeguards:**
  - Two-stage input filtering (rule-based guardrail + LLM security classifier) to block jailbreaks and instruction overrides.
  - Strict context isolation treating retrieved documents and web search results as untrusted data rather than system instructions.
  - Memory-poisoning protection preventing blocked inputs from being written to long-term storage.

---

## Architecture Overview

```text
START
  │
  ▼
[load_memory] ──► Loads cross-session user facts from SQLite
  │
  ▼
[retrieve]    ──► Queries ChromaDB vector store for relevant document chunks
  │
  ▼
[classifier]  ──► Decides if external web search is needed (JSON output)
  │
  ├──(WEB_SEARCH)──► [web_search] ──► Queries Tavily API & numbers sources
  │
  ▼
[model]       ──► Runs input guardrails, builds isolated prompt, invokes LLM & appends citations
  │
  ▼
[save_memory] ──► Extracts/updates durable user facts in SQLite
  │
  ▼
END
```

---

## Project Structure

```text
.
├── agent.py            # Main agent graph, RAG pipeline, memory management, and CLI loop
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md           # Project documentation
```

---

## Prerequisites

- **Python 3.11+** (tested on Python 3.12)
- A running **Ollama** instance (local `http://localhost:11434` or remote API endpoint) with `qwen3:8b` and `nomic-embed-text:latest` available
- A **Tavily API key** for web search

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create and activate a virtual environment:**

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **Linux / macOS:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the root directory (do **not** commit `.env` to GitHub):
   ```env
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_API_KEY=
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

   Optional runtime variables:
   - `AGENT_STORAGE_DIR` (default: `./agent_data`) – directory for SQLite databases and the ChromaDB index.
   - `AGENT_SESSION_ID` (default: `default`) – session identifier for isolating conversation threads.

---

## Usage

### Interactive Terminal Chat
Run the conversational interface:
```bash
python agent.py
```

Supported terminal commands:
- `reset` – clears short-term conversation history and long-term user facts (keeps the RAG vector index intact).
- `exit` – exits the chat loop.

### Indexing Documents for RAG
Before asking questions about local `.txt` files, ingest a directory into the vector store:
```bash
python -c "from agent import ingest; print('Indexed files:', ingest('./your_docs_folder'))"
```