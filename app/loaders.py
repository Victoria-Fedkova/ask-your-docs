"""Turn uploaded files and web pages into plain text pages."""
from dataclasses import dataclass
from io import BytesIO

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader


@dataclass
class Page:
    text: str
    source: str
    page: int | None = None  # 1-based page number for PDFs


class LoaderError(ValueError):
    pass


def load_pdf(data: bytes, name: str) -> list[Page]:
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as exc:  # pypdf raises several error types
        raise LoaderError(f"Could not read PDF '{name}': {exc}") from exc
    pages = []
    for i, p in enumerate(reader.pages, start=1):
        text = (p.extract_text() or "").strip()
        if text:
            pages.append(Page(text=text, source=name, page=i))
    if not pages:
        raise LoaderError(f"No extractable text in '{name}' (scanned PDF?)")
    return pages


def load_text(data: bytes, name: str) -> list[Page]:
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise LoaderError(f"'{name}' is empty")
    return [Page(text=text, source=name)]


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "svg"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines = (line.strip() for line in main.get_text("\n").splitlines())
    return "\n".join(line for line in lines if line)


def load_url(url: str, client: httpx.Client | None = None) -> list[Page]:
    if not url.startswith(("http://", "https://")):
        raise LoaderError("URL must start with http:// or https://")
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=20,
                                    headers={"User-Agent": "ask-your-docs/1.0"})
    try:
        resp = client.get(url)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise LoaderError(f"Could not fetch {url}: {exc}") from exc
    finally:
        if own:
            client.close()
    ctype = resp.headers.get("content-type", "")
    if "pdf" in ctype:
        return load_pdf(resp.content, url)
    text = html_to_text(resp.text) if "html" in ctype or "<html" in resp.text[:500].lower() else resp.text
    if not text.strip():
        raise LoaderError(f"No readable text found at {url}")
    return [Page(text=text, source=url)]


def load_upload(data: bytes, filename: str) -> list[Page]:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return load_pdf(data, filename)
    if lower.endswith((".txt", ".md")):
        return load_text(data, filename)
    raise LoaderError("Supported files: .pdf, .txt, .md")
