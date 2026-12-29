from pathlib import Path
from functools import lru_cache
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from .split_embed import SplitAndEmbed

class VectorStore:
    def __init__(self, persist_directory: str | Path | None = None, collection_name: str | None = None):
        if persist_directory is None:
            persist_directory = Path(__file__).resolve().parents[1] / "chromadb" / "rag"
        self.persist_directory = str(Path(persist_directory).resolve())
        self.collection_name = collection_name or os.getenv("RAG_COLLECTION", "rag")
        self._initialize_vectore_store()
        # Cache only query embeddings. Search still runs against the current index.
        self._embed_query = lru_cache(maxsize=256)(self.embedding_model.embed_query)


    def _initialize_vectore_store(self):
        self.embedding_model = SplitAndEmbed().model
        self.vector_store = Chroma(
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
            embedding_function=self.embedding_model
        )


    def add_documents(self, documents):
        document_objects = [
                    doc if isinstance(doc, Document) else Document(page_content=doc)
                    for doc in documents
                ]
        ids = [f"chunk_{i}" for i in range(len(document_objects))]
        self.vector_store.add_documents(document_objects, ids=ids)
        return self.vector_store

    
    def search(self, query: str, k: int = 3):
        vector = list(self._embed_query(query))
        return self.vector_store.similarity_search_by_vector(vector, k=k)

    def delete_documents(self, ids):
        self.vector_store.delete(ids=ids)
        return self.vector_store



def main():
    vector_store = VectorStore()
    results = vector_store.search("what is sick leave policy?")
    for result in results:
        print(result.page_content[:500])


if __name__ == "__main__":
    main()
