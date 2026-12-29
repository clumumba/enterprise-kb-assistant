from contextlib import asynccontextmanager
from pathlib import Path
import json

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.rag import RagAgent
from src.vectore import VectorStore


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SourceReference(BaseModel):
    id: str
    source: str
    page: int | None = None
    content: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceReference]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create the RAG components once when the API starts.
    vector_store = VectorStore()
    app.state.rag_agent = RagAgent(vector_store)
    yield


app = FastAPI(
    title="RAG API",
    version="1.0.0",
    lifespan=lifespan,
)

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest, request: Request):
    question = payload.question.strip()

    if not question:
        # Whitespace-only questions should fail Pydantic validation in a
        # stricter version. This check keeps the example explicit.
        from fastapi import HTTPException
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    result = request.app.state.rag_agent.answer_with_sources(question)

    return QueryResponse(
        question=question,
        answer=result["answer"],
        sources=result["sources"],
    )


@app.post("/query/stream")
def stream_query(payload: QueryRequest, request: Request):
    from fastapi import HTTPException

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")
    agent = request.app.state.rag_agent

    def events():
        for event in agent.stream_answer(question):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache"})
