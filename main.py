from agent import build_agent
from tools.store_tool import get_collection_stats


BANNER = """
╔══════════════════════════════════════════════════════╗
║        arXiv AI Research Assistant                   ║
║        Powered by LangChain + ChromaDB + Ollama      ║
╚══════════════════════════════════════════════════════╝

Commands:
  /stats    → show what's currently in ChromaDB
  /clear    → wipe ChromaDB and start fresh
  /exit     → quit

Example queries:
  "Find papers on LoRA fine-tuning"
  "Ingest the first 3 papers"
  "What optimizer does the first paper use?"
  "Summarize the methodology of the LoRA paper"
"""


def handle_special_commands(user_input: str) -> bool:
    """
    Handles slash commands outside the agent loop.
    Returns True if a command was handled (skip agent call).
    """
    cmd = user_input.strip().lower()

    if cmd == "/stats":
        stats = get_collection_stats()
        print(f"\n📊 ChromaDB Stats:")
        print(f"   Total chunks    : {stats['total_chunks']}")
        print(f"   Papers ingested : {stats['papers_ingested']}")
        if stats["paper_titles"]:
            print(f"   Papers:")
            for t in stats["paper_titles"]:
                print(f"     - {t}")
        print()
        return True

    if cmd == "/clear":
        from tools.store_tool import clear_vectorstore
        confirm = input("⚠️  This will delete all ingested papers. Confirm? (y/n): ")
        if confirm.lower() == "y":
            result = clear_vectorstore()
            print(f"✅ {result}\n")
        else:
            print("Cancelled.\n")
        return True

    if cmd == "/exit":
        print("Goodbye!")
        raise SystemExit

    return False


def main():
    print(BANNER)

    agent = build_agent()

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            # Handle /commands first
            if user_input.startswith("/"):
                handle_special_commands(user_input)
                continue

            # Run through agent
            print("\nAssistant: ", end="", flush=True)
            response = agent.invoke({"input": user_input})
            print(response["output"])
            print()

        except KeyboardInterrupt:
            print("\n\nUse /exit to quit.")
        except SystemExit:
            break
        except Exception as e:
            print(f"\n[ERROR] {e}\n")


if __name__ == "__main__":
    main()

# from agent import build_agent

# print("hello world")