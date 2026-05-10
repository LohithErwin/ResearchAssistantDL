from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain.tools import tool
import tempfile
import pdfplumber
import os
import arxiv
import json
import ast

client = arxiv.Client()

chroma_persist_dir = "./chroma_db"

embeddings = OllamaEmbeddings(model="nomic-embed-text")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    length_function=len,
    separators=["\n\n", "\n", " ", ""],
)


def extract_pages_from_pdf(pdf_path: str) -> list[str]:
    """Read a PDF and return a list of page texts (one string per page)."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text and text.strip():
                pages.append(text.strip())
    return pages

def build_documents(pages: list[str], metadata_base: dict) -> list[Document]:
    """
    Chunk each page individually to preserve page_number.
    Attaches full metadata to every chunk.
    """
    documents = []
    global_chunk_index = 0

    for page_number, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue

        page_chunks = text_splitter.split_text(page_text)

        for chunk in page_chunks:
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "chunk_text":  chunk,                      # explicit copy for easy access
                        "arxiv_id":    metadata_base["arxiv_id"],  # "2405.12345"
                        "title":       metadata_base["title"],     # "LoRA: Low-Rank Adaptation..."
                        "authors":     metadata_base["authors"],   # "John Doe, Jane Doe"
                        "pdf_url":     metadata_base["pdf_url"],   # direct PDF link
                        "page_number": page_number,                # 4
                        "chunk_index": global_chunk_index,         # 12
                    }
                )
            )
            global_chunk_index += 1

    return documents

@tool
def ingest_paper(metadatas: str) -> str:
    """
    Downloads and ingests arXiv papers into ChromaDB for RAG-based QA.
    Input must be the list returned by the search_arxiv tool.
    Each paper's PDF is downloaded, parsed page-by-page, chunked, embedded,
    and stored with full metadata (title, arxiv_id, page_number, chunk_index).
    Call this before asking any detailed questions about specific papers.
    """
    try:
        metadatas = json.loads(metadatas)
    except json.JSONDecodeError:
        try:
            metadatas = ast.literal_eval(metadatas)  # handles Python-style dicts
        except Exception as e:
            return f"Failed to parse input: {e}. Make sure you pass the raw list from search_arxiv."

    if not isinstance(metadatas, list):
        return "Input must be a list of paper metadata dicts from search_arxiv."
    
    vectorstore = Chroma(
        collection_name="research_papers",
        embedding_function=embeddings,
        persist_directory=chroma_persist_dir,
    )

    success_count = 0
    failed = []

    for m in metadatas:
        arxiv_id = m.get("arxiv_id", "unknown")

        try:
            search  = arxiv.Search(id_list=[arxiv_id])
            results = list(client.results(search))

            if not results:
                print(f"[SKIP] Paper '{arxiv_id}' not found on arXiv.")
                failed.append(arxiv_id)
                continue

            paper = results[0]
            pages: list[str] = []

            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    paper.download_pdf(dirpath=tmpdir, filename="paper.pdf")
                    pdf_path = os.path.join(tmpdir, "paper.pdf")
                    pages = extract_pages_from_pdf(pdf_path)
                    print(f"[OK] Extracted {len(pages)} pages from '{arxiv_id}'")

                except Exception as e:
                    print(f"[WARN] PDF extraction failed for '{arxiv_id}': {e}")

            if not pages:
                print(f"[FALLBACK] Using abstract for '{arxiv_id}'")
                pages = [paper.summary]   # treat abstract as page 1

            metadata_base = {
                "arxiv_id": arxiv_id,
                "title":    m.get("title", paper.title),
                "authors":  m.get("authors", ", ".join(a.name for a in paper.authors)),
                "pdf_url":  m.get("pdf_url", paper.pdf_url),
            }

            documents = build_documents(pages, metadata_base)
            print(f"[OK] Built {len(documents)} chunks for '{arxiv_id}'")

            vectorstore.add_documents(documents)
            print(f"[OK] Ingested '{arxiv_id}' → ChromaDB")
            success_count += 1

        except Exception as e:
            print(f"[ERROR] Failed to ingest '{arxiv_id}': {e}")
            failed.append(arxiv_id)

    summary = f"Ingested {success_count}/{len(metadatas)} papers successfully."
    if failed:
        summary += f" Failed: {', '.join(failed)}"

    return summary