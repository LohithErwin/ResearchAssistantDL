from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_ollama import OllamaLLM


def build_memory(llm) -> ConversationSummaryBufferMemory:
    """
    ConversationSummaryBufferMemory:
      - Keeps last N tokens verbatim (recent turns fully preserved)
      - Summarizes older turns automatically (saves context window)
      - Best of both: recency + long-term awareness
    """
    if llm is None:
        llm = OllamaLLM(model="llama3") 

    memory = ConversationSummaryBufferMemory(
        llm=llm,
        max_token_limit=2000,        
        memory_key="chat_history",   
        return_messages=True,        
        output_key="output",         
    )
    return memory