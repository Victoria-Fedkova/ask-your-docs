"""Turn uploaded files and web pages into plain text pages."""
import ipaddress
import socket
from dataclasses import dataclass
from io import BytesIO
from urllib.parse import urljoin, urlparse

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


MAX_URL_BYTES = 5 * 1024 * 1024


def assert_public_host(host: str) -> None:
    """Refuse URLs that point at this server's own network (SSRF protection)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise LoaderError(f"Could not resolve {host}") from exc
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise LoaderError("URLs pointing to private or local addresses are not allowed")


def load_url(url: str, client: httpx.Client | None = None) -> list[Page]:
    own = client is None
    client = client or httpx.Client(timeout=20, headers={"User-Agent": "ask-your-docs/1.0"})
    try:
        current = url
        for _ in range(5):  # follow redirects by hand so every hop is checked
            parsed = urlparse(current)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise LoaderError("URL must start with http:// or https://")
            assert_public_host(parsed.hostname)
            with client.stream("GET", current) as resp:
                if resp.is_redirect and "location" in resp.headers:
                    current = urljoin(current, resp.headers["location"])
                    continue
                resp.raise_for_status()
                body = b""
                for part in resp.iter_bytes():
                    body += part
                    if len(body) > MAX_URL_BYTES:
                        raise LoaderError("Page is larger than 5 MB")
                ctype = resp.headers.get("content-type", "")
                encoding = resp.encoding or "utf-8"
            break
        else:
            raise LoaderError("Too many redirects")
    except httpx.HTTPError as exc:
        raise LoaderError(f"Could not fetch {url}: {exc}") from exc
    finally:
        if own:
            client.close()
    if "pdf" in ctype:
        return load_pdf(body, url)
    text = body.decode(encoding, errors="replace")
    if "html" in ctype or "<html" in text[:500].lower():
        text = html_to_text(text)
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
