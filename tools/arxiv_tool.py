from langchain.tools import tool
import arxiv
import json

@tool
def search_arxiv(q: str) -> list:
    """Search arXiv for scientific papers given a topic or keyword query.
    Returns a list of papers with metadata including title, authors, 
    abstract summary, and pdf_url. Use this when the user wants to 
    find or discover research papers."""

    try:
        s = arxiv.Search(
            query=q,
            max_results=5,
            sort_by=arxiv.SortCriterion.Relevance,
            sort_order=arxiv.SortOrder.Descending
        )
        client = arxiv.Client()
        results = list(client.results(s))

        if not results:
            return "No papers found for this query."

        metadatas = []
        for p in results:
            meta = {
                "title":       p.title,
                "authors":     ', '.join(a.name for a in p.authors),
                "categories":  p.categories,
                "comment":     p.comment,
                "doi":         p.doi,
                "entry_id":    p.entry_id,
                "pdf_url":     p.pdf_url,
                "journal_ref": p.journal_ref,
                "links":       [str(link.href) for link in p.links], 
                "arxiv_id":    p.get_short_id(),
                "summary":     p.summary
            }
            metadatas.append(meta)

        trimmed = [
            {
                "arxiv_id": m["arxiv_id"],
                "title":    m["title"],
                "authors":  m["authors"][:80],
                "summary":  m["summary"][:300] + "...",
                "pdf_url":  m["pdf_url"],
            }
            for m in metadatas
        ]

        return json.dumps(trimmed) 

    except Exception as e:
        return f"arXiv search failed: {str(e)}"