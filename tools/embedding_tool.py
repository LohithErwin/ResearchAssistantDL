# from langchain_ollama import OllamaEmbeddings
# from langchain_core.embeddings import Embeddings


# def get_embeddings(model: str = "nomic-embed-text") -> Embeddings:
#     """
#     Returns the embedding model used across the entire project.
#     Centralized here so switching models only requires one change.

#     Supported Ollama embedding models:
#       - nomic-embed-text   (default, fast, good quality)
#       - mxbai-embed-large  (larger, higher quality)
#       - all-minilm         (lightweight)
#     """
#     return OllamaEmbeddings(model=model)