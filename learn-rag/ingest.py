"""Build a new Chroma collection offline. Select it with RAG_COLLECTION when serving."""
import argparse
import hashlib

from src.data_loader import data_dir, load_document
from src.split_embed import SplitAndEmbed
from src.vectore import VectorStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, help="New collection name")
    args = parser.parse_args()
    docs = load_document(data_dir)
    chunks = SplitAndEmbed().split(docs)
    if not chunks:
        raise SystemExit("No chunks found; nothing indexed.")
    store = VectorStore(collection_name=args.collection)
    if store.vector_store.get(limit=1)["ids"]:
        raise SystemExit("Collection is not empty. Choose a new collection name.")
    ids = [
        hashlib.sha256(
            f"{i}\0{doc.metadata.get('source', '')}\0{doc.page_content}".encode()
        ).hexdigest()
        for i, doc in enumerate(chunks)
    ]
    for start in range(0, len(chunks), 64):
        store.vector_store.add_documents(chunks[start:start + 64], ids=ids[start:start + 64])
    print(f"Indexed {len(chunks)} chunks into {args.collection}.")
    print("Validate retrieval before switching RAG_COLLECTION to this collection.")


if __name__ == "__main__":
    main()
