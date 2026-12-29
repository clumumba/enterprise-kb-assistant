# Enterprise - KnowledgeBase - Assistant

A document-grounded assistant using LangChain, Chroma, Ollama and FastAPI. It retrieves relevant company documents and generates answers with source citations.

## Setup

From the `learn-rag` directory, install dependencies in a Python environment:

```powershell
python -m pip install -r requirements.txt
```

Run Ollama and make the generation and embedding models available. The application uses `llama3.2` for generation and reads `EMBED_MODEL` and `BASE_URL` from the project environment or `.env`. Use the same embedding model that created the selected collection.

## Run

```powershell
python -m uvicorn api:app --reload
```

Open http://localhost:8000 for the chat interface or http://localhost:8000/docs for the API documentation. The default collection is `rag`. Use the ingestion instructions below to build a new collection.

The API provides `POST /query` for complete JSON answers and `POST /query/stream` for streaming answers. Run `python main.py` for the command-line interface.

## Incremental latency changes

Run commands from learn-rag with a working Python environment and Ollama available.

### 1. Stream generation

The existing POST /query still returns the complete JSON response. POST /query/stream returns newline-delimited JSON events for sources, text chunks and completion. The web page consumes these events as they arrive. Both paths use the same retrieval, prompt, model and citation mapping. Streaming improves time to first visible text and may leave total generation time unchanged.

Check the same question through both endpoints. Compare the evidence and citations, and check for interrupted streams. Generated wording can vary with temperature.

### 2. Cache query embeddings

VectorStore keeps up to 256 exact query embeddings in memory per process. Repeated questions skip the embedding call while still searching the current collection. Answers are generated fresh. This avoids serving stale answers after index updates. Restart the process if the embedding model or its configuration changes. Each worker has its own cache.

Repeat a question and compare retrieval time. The cache is bounded and evicts least recently used entries.

### 3. Separate indexing from serving

Build a new collection explicitly:

```powershell
python ingest.py --collection rag_v2
```

The script refuses to write into a nonempty collection. If a build fails partway, use a new collection name on the next attempt. The original collection remains available for rollback. The script uses the configured embedding model and the existing chunk size and overlap.

Select the validated collection in the serving shell:

```powershell
$env:RAG_COLLECTION = "rag_v2"
python -m uvicorn api:app --reload
```

The CLI `python main.py` also opens the selected index without reindexing. Without RAG_COLLECTION, serving uses the existing `rag` collection. Ensure the embedding model matches the one used to build that collection. To roll back, set RAG_COLLECTION to the previous collection and restart.

## Verification

```powershell
python -m unittest discover -s tests -v
```

Before switching collections, compare representative questions against the old and new indexes, including questions with no supporting evidence. Check retrieved sources, answer completeness and citations. Compare cold and warm response times and first-token time. The unit tests use mocks and do not establish live answer quality.
