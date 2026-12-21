"""FastAPI app: upload documents, add web pages, ask questions."""
import logging
import secrets
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from .config import get_settings
from .demo import DemoSessions, LimitExceeded
from .llm import make_provider
from .loaders import LoaderError, load_upload, load_url
from .rag import RagService
from .store import VectorStore

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
SESSION_COOKIE = "ayd_session"

app = FastAPI(title="Ask Your Docs", version="1.1.0",
              description="Chat with your PDFs and web pages. Answers cite their sources.")

_service: RagService | None = None
_demo: DemoSessions | None = None


def get_demo() -> DemoSessions | None:
    global _demo
    s = get_settings()
    if not s.demo_mode:
        return None
    if _demo is None:
        _demo = DemoSessions(make_provider(s), s)
    return _demo


def session_id(request: Request, response: Response) -> str:
    sid = getattr(request.state, "sid", None)
    if sid:
        return sid
    sid = request.cookies.get(SESSION_COOKIE)
    if not sid or len(sid) > 64:
        sid = secrets.token_urlsafe(24)
    request.state.sid = sid
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    # SameSite=None lets the demo work inside an iframe on another site; it requires HTTPS.
    response.set_cookie(SESSION_COOKIE, sid, httponly=True, secure=https,
                        samesite="none" if https else "lax",
                        max_age=get_settings().demo_session_ttl_minutes * 60)
    return sid


def client_ip(request: Request, trusted_hops: int) -> str:
    """The visitor's address, as seen by the outermost proxy we trust.

    The left part of X-Forwarded-For is written by the client and can be anything, so only
    the entries appended by our own proxies are believed.
    """
    peer = request.client.host if request.client else "unknown"
    if trusted_hops <= 0:
        return peer
    hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
    return hops[-trusted_hops] if len(hops) >= trusted_hops else (hops[0] if hops else peer)


def get_service(request: Request, response: Response,
                demo: DemoSessions | None = Depends(get_demo)) -> RagService:
    if demo is not None:
        return demo.get(session_id(request, response))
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


def _limit(exc: LimitExceeded) -> HTTPException:
    return HTTPException(429, str(exc))


@app.exception_handler(OpenAIError)
def ai_unavailable(request: Request, exc: OpenAIError):
    log.warning("AI provider error: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "The AI service is temporarily unavailable. Please try again later."})


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    """Liveness check. Never calls the AI provider, so the service stays up if it is down."""
    s = get_settings()
    info = {"status": "ok", "provider": "openai" if s.openai_api_key else "offline", "demo": s.demo_mode}
    if s.demo_mode:
        info["limits"] = {"documents": s.demo_max_documents, "questions_per_hour": s.demo_questions_per_hour,
                          "upload_mb": s.demo_max_upload_mb}
    return info


def _ingest(svc: RagService, demo: DemoSessions | None, pages) -> dict:
    if demo is not None:
        try:
            demo.check_document_limit(svc, pages[0].source)
        except LimitExceeded as exc:
            raise _limit(exc) from exc
    return {"source": pages[0].source, "chunks": svc.ingest(pages)}


@app.post("/api/documents/upload")
async def upload(file: UploadFile = File(...), svc: RagService = Depends(get_service),
                 demo: DemoSessions | None = Depends(get_demo)):
    s = get_settings()
    limit_mb = s.demo_max_upload_mb if demo is not None else s.max_upload_mb
    data = await file.read(limit_mb * 1024 * 1024 + 1)
    if len(data) > limit_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {limit_mb} MB")
    try:
        pages = load_upload(data, file.filename or "upload")
    except LoaderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _ingest(svc, demo, pages)


@app.post("/api/documents/url")
def add_url(body: UrlIn, svc: RagService = Depends(get_service),
            demo: DemoSessions | None = Depends(get_demo)):
    try:
        pages = load_url(body.url)
    except LoaderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _ingest(svc, demo, pages)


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
def ask(body: QuestionIn, request: Request, response: Response,
        svc: RagService = Depends(get_service), demo: DemoSessions | None = Depends(get_demo)):
    if not len(svc.store):
        raise HTTPException(400, "Add a document or URL first")
    if demo is not None:
        try:
            demo.check_question("s:" + session_id(request, response), "ip:" + client_ip(request, get_settings().trusted_proxy_hops))
        except LimitExceeded as exc:
            raise _limit(exc) from exc
    return asdict(svc.ask(body.question))
