from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from .data_loader import load_document, data_dir
from pathlib import Path
import os

project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

embed_model = os.getenv("EMBED_MODEL")
base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
if not embed_model:
    raise ValueError("EMBED_MODEL environment variable is not set")

model = OllamaEmbeddings(
    model=embed_model,
    base_url=base_url
)

class SplitAndEmbed:
    def __init__(self, chunk_size=600, chunk_overlap=150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = self._load_model()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

    def split(self, documents):
        return self.splitter.split_documents(documents)

    def _load_model(self) -> OllamaEmbeddings:
        try:
            return OllamaEmbeddings(
                model=embed_model, #type: ignore
                base_url=base_url
            )
        except Exception as e:
            raise ValueError(f"Failed to load model: {e}")  

    def generate_embeddings(self, chunks):
        return self.model.embed_documents([chunk.page_content for chunk in chunks])

def main():
    docs = load_document(data_dir)
    splitter = SplitAndEmbed()
    chunks = splitter.split(docs)
    print(f"Generated {len(chunks)} chunks")
    embeddings = splitter.generate_embeddings(chunks)
    print(f"Generated {len(embeddings)} embeddings")

if __name__ == "__main__":
    main()
