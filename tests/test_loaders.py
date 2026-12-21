import httpx
import pytest

from app.loaders import LoaderError, html_to_text, load_pdf, load_upload, load_url
from tests.conftest import make_pdf


def test_pdf_pages_are_numbered():
    pages = load_pdf(make_pdf(["First page text", "Second page text"]), "doc.pdf")
    assert [(p.page, p.text) for p in pages] == [(1, "First page text"), (2, "Second page text")]


def test_bad_pdf_raises():
    with pytest.raises(LoaderError):
        load_pdf(b"not a pdf", "x.pdf")


def test_unsupported_extension():
    with pytest.raises(LoaderError):
        load_upload(b"data", "image.png")


def test_html_to_text_drops_boilerplate():
    html = "<html><nav>Menu</nav><main><h1>Title</h1><p>Body text</p></main><script>x=1</script></html>"
    assert html_to_text(html) == "Title\nBody text"


@pytest.fixture
def public_dns(monkeypatch):
    monkeypatch.setattr("app.loaders.assert_public_host", lambda host: None)


def test_load_url_with_mock_transport(public_dns):
    def handler(request):
        return httpx.Response(200, html="<html><body><p>Refunds take 14 days.</p></body></html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pages = load_url("https://example.com/faq", client=client)
    assert pages[0].text == "Refunds take 14 days." and pages[0].source == "https://example.com/faq"


def test_load_url_rejects_non_http():
    with pytest.raises(LoaderError):
        load_url("file:///etc/passwd")


def test_redirects_are_followed_and_checked(monkeypatch):
    seen = []
    monkeypatch.setattr("app.loaders.assert_public_host", seen.append)

    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://docs.example.org/new"})
        return httpx.Response(200, text="Moved content", headers={"content-type": "text/plain"})

    pages = load_url("https://example.com/old", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert pages[0].text == "Moved content" and seen == ["example.com", "docs.example.org"]


def test_large_pages_are_refused(public_dns):
    big = b"x" * (5 * 1024 * 1024 + 10)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=big)))
    with pytest.raises(LoaderError):
        load_url("https://example.com/big", client=client)
