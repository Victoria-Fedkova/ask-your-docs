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


def test_load_url_with_mock_transport():
    def handler(request):
        return httpx.Response(200, html="<html><body><p>Refunds take 14 days.</p></body></html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pages = load_url("https://example.com/faq", client=client)
    assert pages[0].text == "Refunds take 14 days." and pages[0].source == "https://example.com/faq"


def test_load_url_rejects_non_http():
    with pytest.raises(LoaderError):
        load_url("file:///etc/passwd")
