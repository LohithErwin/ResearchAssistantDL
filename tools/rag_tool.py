from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

chroma_persist_dir = "./chroma_db"

embeddings = OllamaEmbeddings(model="nomic-embed-text")

llm = OllamaLLM(model="gemma4:e4b")

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an expert research assistant. Answer the question using ONLY 
the provided context from scientific papers. Be precise and technical.

If the context doesn't contain enough information, say:
"The ingested papers don't cover this — try ingesting more papers first."

Context:
{context}

Question:
{question}

Answer with citations (paper title + page number):
"""
)

def format_docs_with_citations(docs) -> str:
    """Formats retrieved chunks into a context string with source info."""
    formatted = []
    for doc in docs:
        m = doc.metadata
        source = (
            f"[{m.get('title', 'Unknown')} | "
            f"arXiv: {m.get('arxiv_id', 'N/A')} | "
            f"Page {m.get('page_number', 'N/A')} | "
            f"Chunk {m.get('chunk_index', 'N/A')}]"
        )
        formatted.append(f"{source}\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


@tool
def rag_qa(question: str) -> str:
    """
    Answer detailed questions about scientific papers using RAG over ChromaDB.
    Use this AFTER papers have been ingested via ingest_paper.
    Retrieves the most relevant chunks from stored papers and generates
    a grounded answer with citations (title, arxiv_id, page number).
    Input should be a specific question about paper content.
    """
    try:
        vectorstore = Chroma(
            collection_name="research_papers",
            embedding_function=embeddings,
            persist_directory=chroma_persist_dir,
        )

        if vectorstore._collection.count() == 0:
            return "ChromaDB is empty. Please ingest papers first using ingest_paper."

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        rag_chain = (
            {
                "context":  retriever | format_docs_with_citations,
                "question": RunnablePassthrough()
            }
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )

        answer = rag_chain.invoke(question)

        docs = retriever.invoke(question)
        sources = []
        seen = set()
        for doc in docs:
            m   = doc.metadata
            key = (m.get("arxiv_id"), m.get("page_number"))
            if key not in seen:
                seen.add(key)
                sources.append(
                    f"  - {m.get('title', 'Unknown Title')}\n"
                    f"    arXiv: {m.get('arxiv_id', 'N/A')} | "
                    f"Page {m.get('page_number', 'N/A')} | "
                    f"PDF: {m.get('pdf_url', 'N/A')}"
                )

        source_block = "\n\nSources:\n" + "\n".join(sources) if sources else ""
        return answer + source_block

    except Exception as e:
        return f"RAG QA failed: {str(e)}"