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
