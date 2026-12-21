from tests.conftest import make_pdf


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["provider"] == "offline"


def test_ask_before_upload_is_rejected(client):
    assert client.post("/api/ask", json={"question": "anything?"}).status_code == 400


def test_upload_pdf_then_ask_with_page_citation(client):
    pdf = make_pdf(["Introduction to the handbook.", "Vacation policy: employees get 24 paid days per year."])
    r = client.post("/api/documents/upload", files={"file": ("handbook.pdf", pdf, "application/pdf")})
    assert r.status_code == 200 and r.json()["chunks"] == 2

    r = client.post("/api/ask", json={"question": "How many paid vacation days do employees get?"})
    body = r.json()
    assert r.status_code == 200
    assert body["sources"][0] == {**body["sources"][0], "source": "handbook.pdf", "page": 2}
    assert "24 paid days" in body["answer"]


def test_list_and_delete_documents(client):
    client.post("/api/documents/upload", files={"file": ("notes.txt", b"Some notes", "text/plain")})
    assert client.get("/api/documents").json() == [{"source": "notes.txt", "chunks": 1}]
    assert client.delete("/api/documents", params={"source": "notes.txt"}).status_code == 200
    assert client.get("/api/documents").json() == []
    assert client.delete("/api/documents", params={"source": "notes.txt"}).status_code == 404


def test_bad_upload_type(client):
    r = client.post("/api/documents/upload", files={"file": ("x.png", b"123", "image/png")})
    assert r.status_code == 400


def test_index_page_served(client):
    assert "Ask Your Docs" in client.get("/").text


def _request(xff: str | None, peer: str = "10.0.0.1"):
    from starlette.requests import Request

    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


def test_client_ip_ignores_spoofed_forwarded_for():
    from app.main import client_ip

    spoofed = _request("1.2.3.4, 203.0.113.7, 10.1.1.1")  # client wrote 1.2.3.4
    assert client_ip(spoofed, trusted_hops=2) == "203.0.113.7"
    assert client_ip(spoofed, trusted_hops=0) == "10.0.0.1"  # no proxy trusted: socket peer
    assert client_ip(_request(None), trusted_hops=2) == "10.0.0.1"


def test_upload_runs_blocking_work_off_the_event_loop(client, monkeypatch):
    import asyncio

    from app import main

    on_loop = []
    real = main.load_upload

    def spy(data, name):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:  # no running loop: we are in a worker thread
            on_loop.append(False)
        return real(data, name)

    monkeypatch.setattr(main, "load_upload", spy)
    assert client.post("/api/documents/upload", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 200
    assert on_loop == [False]
