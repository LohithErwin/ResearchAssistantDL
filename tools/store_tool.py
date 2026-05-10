from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


chroma_persist_dir = "./chroma_db"


def get_vectorstore() -> Chroma:
    """
    Returns the shared ChromaDB vectorstore instance.
    Creates the collection if it doesn't exist yet.
    Safe to call multiple times — reuses existing data.
    """
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectorstore = Chroma(
        collection_name="research_papers",
        embedding_function=embeddings,
        persist_directory=chroma_persist_dir,
    )
    return vectorstore


def get_collection_stats() -> dict:
    """Returns basic stats about what's currently stored in ChromaDB."""
    vectorstore = get_vectorstore()
    count       = vectorstore._collection.count()

    # Pull unique paper titles from metadata
    if count > 0:
        results = vectorstore._collection.get(include=["metadatas"])
        titles  = list({
            m.get("title", "Unknown")
            for m in results["metadatas"]
            if m
        })
    else:
        titles = []

    return {
        "total_chunks":   count,
        "papers_ingested": len(titles),
        "paper_titles":   titles,
    }


def clear_vectorstore() -> str:
    """Wipes the entire ChromaDB collection. Use with caution."""
    vectorstore = get_vectorstore()
    vectorstore._collection.delete(
        where={"arxiv_id": {"$ne": ""}}   # delete all documents
    )
    return "ChromaDB collection cleared."