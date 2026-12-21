"""FastAPI app: upload documents, add web pages, ask questions."""
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .llm import make_provider
from .loaders import LoaderError, load_upload, load_url
from .rag import RagService
from .store import VectorStore

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Ask Your Docs", version="1.0.0",
              description="Chat with your PDFs and web pages. Answers cite their sources.")

_service: RagService | None = None


def get_service() -> RagService:
    global _service
    if _service is None:
        s = get_settings()
        _service = RagService(make_provider(s), VectorStore(s.data_dir),
                              s.chunk_size, s.chunk_overlap, s.top_k)
    return _service


class UrlIn(BaseModel):
    url: str = Field(examples=["https://en.wikipedia.org/wiki/Retrieval-augmented_generation"])


class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health(svc: RagService = Depends(get_service)):
    return {"status": "ok", "provider": svc.provider.name, "chunks": len(svc.store)}


@app.post("/api/documents/upload")
async def upload(file: UploadFile = File(...), svc: RagService = Depends(get_service)):
    data = await file.read()
    if len(data) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "File too large")
    try:
        pages = load_upload(data, file.filename or "upload")
    except LoaderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"source": pages[0].source, "chunks": svc.ingest(pages)}


@app.post("/api/documents/url")
def add_url(body: UrlIn, svc: RagService = Depends(get_service)):
    try:
        pages = load_url(body.url)
    except LoaderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"source": body.url, "chunks": svc.ingest(pages)}


@app.get("/api/documents")
def list_documents(svc: RagService = Depends(get_service)):
    return [{"source": s, "chunks": n} for s, n in svc.store.sources().items()]


@app.delete("/api/documents")
def delete_document(source: str, svc: RagService = Depends(get_service)):
    removed = svc.store.remove_source(source)
    if not removed:
        raise HTTPException(404, "No such document")
    return {"removed_chunks": removed}


@app.post("/api/ask")
def ask(body: QuestionIn, svc: RagService = Depends(get_service)):
    if not len(svc.store):
        raise HTTPException(400, "Add a document or URL first")
    return asdict(svc.ask(body.question))
