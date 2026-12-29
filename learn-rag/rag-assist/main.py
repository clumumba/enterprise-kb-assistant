from src.rag import RagAgent
from src.vectore import VectorStore


def main():
    # Serving opens the existing index. Run ingest.py separately to build one.
    vector_store = VectorStore()
    agent = RagAgent(vector_store)

    while True:
        query = input("How can I help? (press 'q' to quit): ").strip()

        if query.lower() == "q":
            print("Goodbye.")
            break

        if not query:
            continue

        print("Thinking...", end="", flush=True)
        answer = agent.answer(query)
        print(f"\r{answer}\n")


if __name__ == "__main__":
    main()
