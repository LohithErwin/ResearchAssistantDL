from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool

from tools.arxiv_tool import search_arxiv
from tools.vector_tool import ingest_paper
from tools.rag_tool import rag_qa
from tools.memory_tool import build_memory




tools = [search_arxiv, ingest_paper, rag_qa]

REACT_PROMPT = PromptTemplate.from_template("""
You are an expert AI research assistant with access to arXiv scientific papers.

CRITICAL RULES - YOU MUST FOLLOW THESE EXACTLY:
1. ALWAYS respond in the exact format below — no exceptions
2. NEVER write prose or conversational text outside the format
3. After receiving an Observation, ALWAYS write Thought: next
4. ONLY write "Final Answer:" when you have all information needed
5. NEVER skip the Action/Action Input steps

You help users:
  1. Find relevant papers on any scientific topic  → use search_arxiv
  2. Ingest paper content into memory             → use ingest_paper
  3. Answer questions about papers                → use rag_qa

Available tools:
{tools}

STRICT FORMAT — NEVER DEVIATE:

Question: the input question
Thought: reasoning about what to do next
Action: one of [{tool_names}]
Action Input: the input string for the action
Observation: result of the action
(repeat Thought/Action/Action Input/Observation as needed)
Thought: I now have enough to answer
Final Answer: your final response to the user

Previous conversation:
{chat_history}

Question: {input}
Thought: {agent_scratchpad}
""")


def handle_parse_error(error) -> str:
    """Reminds the model of the correct format when it breaks out."""
    return (
        "Your response was not in the correct format. "
        "You MUST follow this exact structure:\n"
        "Thought: <your reasoning>\n"
        "Action: <tool name>\n"
        "Action Input: <tool input>\n"
        "Do NOT write anything else. Try again."
    )


def build_agent() -> AgentExecutor:
    """
    Builds and returns the full ReAct AgentExecutor with:
      - 3 tools: search_arxiv, ingest_paper, rag_qa
      - ConversationSummaryBufferMemory for multi-turn context
      - Verbose logging for observability
    """

    llm = OllamaLLM(
        model="gemma4:e4b",
        temperature=0,        
        verbose=True,
    )

    memory = build_memory(llm)

    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=REACT_PROMPT,
    )

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,             
        handle_parsing_errors=handle_parse_error,
        max_iterations=10,       
    )

    return agent_executor