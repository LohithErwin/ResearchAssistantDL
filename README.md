# 🔬 arXiv AI Research Assistant

An agentic AI research assistant built with LangChain, ChromaDB, and Ollama. It searches arXiv for scientific papers, ingests and chunks them page-by-page, and answers detailed questions using RAG with full source citations.

---

## 🧠 What It Does

- **Searches arXiv** for scientific papers by topic or keyword
- **Downloads & parses PDFs** page-by-page for accurate citations
- **Stores chunks in ChromaDB** with full metadata (title, arxiv_id, page_number, chunk_index)
- **Answers questions via RAG** — grounded answers with exact source citations
- **Maintains conversation memory** across multi-turn sessions
- **Runs fully locally** — no API keys, no data leaves your machine



### CLI Commands

| Command | Description |
|---|---|
| `/stats` | Show what's currently stored in ChromaDB |
| `/clear` | Wipe ChromaDB and start fresh |
| `/exit` | Quit the assistant |

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| Agent framework | LangChain ReAct Agent |
| LLM | Ollama (`gemma4:e4b`) |
| Embeddings | Ollama (`nomic-embed-text`) |
| Vector store | ChromaDB (persistent local) |
| Paper source | arXiv API (`arxiv` library) |
| PDF parsing | pdfplumber |
| Text chunking | LangChain `RecursiveCharacterTextSplitter` |
| Memory | LangChain `ConversationSummaryBufferMemory` |

---

## 🔁 Agent Flow

```
User Query
    ↓
ReAct Agent (gemma4:e4b)
    ↓ selects tool
  ┌─────────────────────────────┐
  │  search_arxiv               │  → finds papers on arXiv
  │  ingest_paper               │  → downloads PDF, chunks, stores in ChromaDB
  │  rag_qa                     │  → retrieves chunks, answers with citations
  └─────────────────────────────┘
    ↓
Final Answer → User
    ↓
Memory updated
```




