"""Per-visitor sessions and usage limits for the public demo."""

import logging
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_pages
from .config import Settings
from .llm import Provider
from .loaders import load_upload
from .rag import RagService
from .store import VectorStore

log = logging.getLogger(__name__)

SAMPLE = Path(__file__).parent / "samples" / "sample-handbook.md"


class LimitExceeded(Exception):
    pass


@dataclass
class _Session:
    service: RagService
    last_seen: float = field(default_factory=time.monotonic)


class DemoSessions:
    """Keeps one in-memory RagService per browser session and enforces limits."""

    def __init__(self, provider: Provider, settings: Settings, clock: Callable[[], float] = time.monotonic):
        self.provider = provider
        self.s = settings
        self.clock = clock
        self._sessions: OrderedDict[str, _Session] = OrderedDict()  # least recently used first
        self._questions: defaultdict[str, deque[float]] = defaultdict(deque)
        self._day: tuple[int | None, int] = (None, 0)  # (day number, questions asked that day)
        self._lock = threading.Lock()
        self._sample: tuple[list[Chunk], np.ndarray] | None = None

    def _sample_index(self) -> tuple[list[Chunk], np.ndarray]:
        # Embed the sample once and copy it into each new session.
        if self._sample is None:
            pages = load_upload(SAMPLE.read_bytes(), SAMPLE.name)
            chunks = chunk_pages(pages, self.s.chunk_size, self.s.chunk_overlap)
            self._sample = (chunks, self.provider.embed([c.text for c in chunks]))
        return self._sample

    def get(self, session_id: str) -> RagService:
        now = self.clock()
        with self._lock:
            ttl = self.s.demo_session_ttl_minutes * 60
            while self._sessions and now - next(iter(self._sessions.values())).last_seen > ttl:
                self._sessions.popitem(last=False)
            sess = self._sessions.get(session_id)
            if sess is None:
                # Every cookie-less request starts a session, so cap them to bound memory.
                while len(self._sessions) >= self.s.demo_max_sessions:
                    self._sessions.popitem(last=False)
                store = VectorStore()
                try:
                    chunks, vectors = self._sample_index()
                    store.add(list(chunks), vectors.copy())
                except Exception:  # the AI provider is down: start empty, retry for the next session
                    log.exception("Could not index the sample document")
                sess = _Session(
                    RagService(self.provider, store, self.s.chunk_size, self.s.chunk_overlap, self.s.top_k), now
                )
                self._sessions[session_id] = sess
            sess.last_seen = now
            self._sessions.move_to_end(session_id)
            return sess.service

    def check_document_limit(self, service: RagService, source: str) -> None:
        sources = service.store.sources()
        if source not in sources and len(sources) >= self.s.demo_max_documents + 1:  # +1 for the sample
            raise LimitExceeded(
                f"The demo holds up to {self.s.demo_max_documents} of your documents. Remove one to add another."
            )

    def check_question(self, *keys: str) -> None:
        """Count one question against each key (session, IP) and the global daily cap."""
        now = self.clock()
        day = int(time.time() // 86400)
        with self._lock:
            if self._day[0] != day:
                self._day = (day, 0)
                # Once a day, forget visitors with no questions in the last hour.
                for key in [k for k, q in self._questions.items() if not q or now - q[-1] > 3600]:
                    del self._questions[key]
            if self._day[1] >= self.s.demo_daily_question_cap:
                raise LimitExceeded("The demo has reached its daily limit. Please try again tomorrow.")
            for key in keys:
                q = self._questions[key]
                while q and now - q[0] > 3600:
                    q.popleft()
                if len(q) >= self.s.demo_questions_per_hour:
                    raise LimitExceeded(
                        f"You've reached the demo limit of {self.s.demo_questions_per_hour} questions per hour."
                    )
            for key in keys:
                self._questions[key].append(now)
            self._day = (day, self._day[1] + 1)
