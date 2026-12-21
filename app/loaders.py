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


def resolve_public_host(host: str) -> str:
    """Resolve `host` and return an address to connect to, refusing private networks (SSRF).

    The caller must connect to the returned address rather than resolve the name again:
    a second lookup could return a different, internal address (DNS rebinding).
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise LoaderError(f"Could not resolve {host}") from exc
    addresses = [str(info[4][0]) for info in infos]
    for address in addresses:
        if not ipaddress.ip_address(address).is_global:
            raise LoaderError("URLs pointing to private or local addresses are not allowed")
    return addresses[0]


def _fetch(client: httpx.Client, url: str) -> tuple[bytes, str, str] | str:
    """GET one URL pinned to its checked address. Returns (body, content type, encoding),
    or the next URL when the response is a redirect."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise LoaderError("URL must start with http:// or https://")
    address = resolve_public_host(parsed.hostname)
    host_header = parsed.hostname + (f":{parsed.port}" if parsed.port else "")
    pinned = httpx.URL(url).copy_with(host=address)
    # Connect to the checked IP; Host and TLS SNI still carry the name, so virtual hosts
    # and certificate checks work as usual.
    with client.stream("GET", pinned, headers={"Host": host_header},
                       extensions={"sni_hostname": parsed.hostname}) as resp:
        if resp.is_redirect and "location" in resp.headers:
            return urljoin(url, resp.headers["location"])
        resp.raise_for_status()
        body = bytearray()
        for part in resp.iter_bytes():
            body += part
            if len(body) > MAX_URL_BYTES:
                raise LoaderError("Page is larger than 5 MB")
        return bytes(body), resp.headers.get("content-type", ""), resp.encoding or "utf-8"


def load_url(url: str, client: httpx.Client | None = None) -> list[Page]:
    own = client is None
    # trust_env=False: requests go straight to the pinned address, never via an env proxy.
    client = client or httpx.Client(timeout=20, trust_env=False, headers={"User-Agent": "ask-your-docs/1.0"})
    try:
        current = url
        for _ in range(5):  # follow redirects by hand so every hop is checked
            result = _fetch(client, current)
            if isinstance(result, str):
                current = result
                continue
            body, ctype, encoding = result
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
