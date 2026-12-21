"""FastAPI app: upload documents, add web pages, ask questions."""

import logging
import secrets
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .demo import DemoSessions, LimitExceeded
from .llm import Provider, make_provider
from .loaders import LoaderError, Page, load_upload, load_url
from .rag import RagService
from .store import VectorStore

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
SESSION_COOKIE = "ayd_session"


class UrlIn(BaseModel):
    url: str = Field(examples=["https://en.wikipedia.org/wiki/Retrieval-augmented_generation"])


class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


# ----- dependencies -----------------------------------------------------------------------


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_demo(request: Request) -> DemoSessions | None:
    demo: DemoSessions | None = request.app.state.demo
    return demo


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
DemoDep = Annotated[DemoSessions | None, Depends(get_demo)]


def session_id(request: Request, response: Response) -> str:
    sid: str | None = getattr(request.state, "sid", None)
    if sid:
        return sid
    sid = request.cookies.get(SESSION_COOKIE)
    if not sid or len(sid) > 64:
        sid = secrets.token_urlsafe(24)
    request.state.sid = sid
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    # SameSite=None lets the demo work inside an iframe on another site; it requires HTTPS.
    response.set_cookie(
        SESSION_COOKIE,
        sid,
        httponly=True,
        secure=https,
        samesite="none" if https else "lax",
        max_age=request.app.state.settings.demo_session_ttl_minutes * 60,
    )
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


def get_service(request: Request, response: Response, demo: DemoDep) -> RagService:
    if demo is not None:
        return demo.get(session_id(request, response))
    service: RagService = request.app.state.service
    return service


ServiceDep = Annotated[RagService, Depends(get_service)]


def _limit(exc: LimitExceeded) -> HTTPException:
    return HTTPException(429, str(exc))


def _ingest(svc: RagService, demo: DemoSessions | None, pages: list[Page]) -> dict[str, object]:
    if demo is not None:
        try:
            demo.check_document_limit(svc, pages[0].source)
        except LimitExceeded as exc:
            raise _limit(exc) from exc
    return {"source": pages[0].source, "chunks": svc.ingest(pages)}


# ----- app --------------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None, provider: Provider | None = None, store: VectorStore | None = None
) -> FastAPI:
    """Build the app. Tests pass their own settings, provider and store; production uses env."""
    settings = settings or get_settings()
    provider = provider or make_provider(settings)

    app = FastAPI(
        title="Ask Your Docs",
        version="1.2.0",
        description="Chat with your PDFs and web pages. Answers cite their sources.",
    )
    app.state.settings = settings
    if settings.demo_mode:
        app.state.demo, app.state.service = DemoSessions(provider, settings), None
    else:
        app.state.demo = None
        app.state.service = RagService(
            provider,
            store or VectorStore(settings.data_dir),
            settings.chunk_size,
            settings.chunk_overlap,
            settings.top_k,
        )

    @app.exception_handler(OpenAIError)
    def ai_unavailable(request: Request, exc: OpenAIError) -> JSONResponse:
        log.warning("AI provider error: %s", exc)
        return JSONResponse(
            status_code=503, content={"detail": "The AI service is temporarily unavailable. Please try again later."}
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health(s: SettingsDep) -> dict[str, object]:
        """Liveness check. Never calls the AI provider, so the service stays up if it is down."""
        info: dict[str, object] = {"status": "ok", "provider": provider.name, "demo": s.demo_mode}
        if s.demo_mode:
            info["limits"] = {
                "documents": s.demo_max_documents,
                "questions_per_hour": s.demo_questions_per_hour,
                "upload_mb": s.demo_max_upload_mb,
            }
        return info

    @app.post("/api/documents/upload")
    async def upload(
        file: Annotated[UploadFile, File()], svc: ServiceDep, demo: DemoDep, s: SettingsDep
    ) -> dict[str, object]:
        limit_mb = s.demo_max_upload_mb if demo is not None else s.max_upload_mb
        data = await file.read(limit_mb * 1024 * 1024 + 1)
        if len(data) > limit_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {limit_mb} MB")
        # PDF parsing and embedding are blocking work: keep them off the event loop so one
        # large upload doesn't stall every other request.
        try:
            pages = await run_in_threadpool(load_upload, data, file.filename or "upload")
        except LoaderError as exc:
            raise HTTPException(400, str(exc)) from exc
        return await run_in_threadpool(_ingest, svc, demo, pages)

    @app.post("/api/documents/url")
    def add_url(body: UrlIn, svc: ServiceDep, demo: DemoDep) -> dict[str, object]:
        try:
            pages = load_url(body.url)
        except LoaderError as exc:
            raise HTTPException(400, str(exc)) from exc
        return _ingest(svc, demo, pages)

    @app.get("/api/documents")
    def list_documents(svc: ServiceDep) -> list[dict[str, object]]:
        return [{"source": s, "chunks": n} for s, n in svc.store.sources().items()]

    @app.delete("/api/documents")
    def delete_document(source: str, svc: ServiceDep) -> dict[str, int]:
        removed = svc.store.remove_source(source)
        if not removed:
            raise HTTPException(404, "No such document")
        return {"removed_chunks": removed}

    @app.post("/api/ask")
    def ask(
        body: QuestionIn, request: Request, response: Response, svc: ServiceDep, demo: DemoDep, s: SettingsDep
    ) -> dict[str, object]:
        if not len(svc.store):
            raise HTTPException(400, "Add a document or URL first")
        if demo is not None:
            try:
                demo.check_question(
                    "s:" + session_id(request, response), "ip:" + client_ip(request, s.trusted_proxy_hops)
                )
            except LimitExceeded as exc:
                raise _limit(exc) from exc
        return asdict(svc.ask(body.question))

    return app
