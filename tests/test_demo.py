import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.demo import DemoSessions, LimitExceeded
from app.llm import OfflineProvider
from app.loaders import LoaderError, resolve_public_host
from app.main import create_app


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def settings():
    return Settings(
        demo_mode=True,
        demo_questions_per_hour=2,
        demo_max_documents=1,
        demo_daily_question_cap=100,
        demo_session_ttl_minutes=10,
        _env_file=None,
    )


@pytest.fixture
def demo_app(settings):
    return create_app(settings, provider=OfflineProvider())


@pytest.fixture
def demo_client(demo_app):
    return TestClient(demo_app)


def test_new_session_has_sample_document(settings):
    svc = DemoSessions(OfflineProvider(), settings).get("a")
    assert list(svc.store.sources()) == ["sample-handbook.md"]
    assert svc.ask("How many vacation days do we get?").sources[0].source == "sample-handbook.md"


def test_sessions_are_isolated_and_expire(settings):
    clock = Clock()
    demo = DemoSessions(OfflineProvider(), settings, clock=clock)
    from app.loaders import Page

    demo.get("a").ingest([Page("secret of a", "a.txt")])
    assert "a.txt" not in demo.get("b").store.sources()
    clock.t = 11 * 60  # past the TTL, untouched sessions are dropped
    demo.get("b")
    assert "a.txt" not in demo.get("a").store.sources()


def test_question_limit_per_hour(settings):
    clock = Clock()
    demo = DemoSessions(OfflineProvider(), settings, clock=clock)
    demo.check_question("s1")
    demo.check_question("s1")
    with pytest.raises(LimitExceeded):
        demo.check_question("s1")
    clock.t = 3601
    demo.check_question("s1")


def test_daily_cap(settings):
    settings.demo_daily_question_cap = 1
    demo = DemoSessions(OfflineProvider(), settings)
    demo.check_question("x")
    with pytest.raises(LimitExceeded):
        demo.check_question("y")


def test_api_demo_flow(demo_app, demo_client):
    h = demo_client.get("/api/health").json()
    assert h["demo"] is True and h["limits"]["documents"] == 1
    assert demo_client.get("/api/documents").json()[0]["source"] == "sample-handbook.md"

    r = demo_client.post("/api/documents/upload", files={"file": ("mine.txt", b"Parking is on level 2.", "text/plain")})
    assert r.status_code == 200
    r = demo_client.post("/api/documents/upload", files={"file": ("two.txt", b"More", "text/plain")})
    assert r.status_code == 429  # over the document limit

    # a second visitor (no cookie) does not see the first visitor's file
    other = TestClient(demo_app)
    assert [d["source"] for d in other.get("/api/documents").json()] == ["sample-handbook.md"]

    assert demo_client.post("/api/ask", json={"question": "Where is parking?"}).status_code == 200
    assert demo_client.post("/api/ask", json={"question": "Where is parking?"}).status_code == 200
    assert demo_client.post("/api/ask", json={"question": "Where is parking?"}).status_code == 429


def test_private_addresses_are_refused():
    for host in ["127.0.0.1", "localhost", "10.0.0.5", "169.254.169.254"]:
        with pytest.raises(LoaderError):
            resolve_public_host(host)


class BrokenProvider(OfflineProvider):
    name = "openai"

    def embed(self, texts):
        import httpx
        from openai import APIConnectionError

        raise APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))


def test_service_stays_up_when_ai_provider_fails(settings):
    client = TestClient(create_app(settings, provider=BrokenProvider()))
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/documents").json() == []  # sample could not be indexed, but no crash
    r = client.post("/api/documents/upload", files={"file": ("a.txt", b"hello there", "text/plain")})
    assert r.status_code == 503 and "temporarily unavailable" in r.json()["detail"]


def test_session_count_is_capped(settings):
    settings.demo_max_sessions = 2
    demo = DemoSessions(OfflineProvider(), settings)
    demo.get("a")
    demo.get("b")
    demo.get("a")  # a is now the most recently used
    demo.get("c")  # evicts b, the least recently used
    assert set(demo._sessions) == {"a", "c"}
