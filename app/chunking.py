"""Split text into overlapping chunks, preferring paragraph and sentence breaks."""
import re
from dataclasses import dataclass

from .loaders import Page


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None


_BREAKS = ["\n\n", "\n", ". ", " "]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = re.sub(r"[ \t]+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for sep in _BREAKS:
                cut = window.rfind(sep)
                if cut > size // 2:  # only break if we keep at least half a chunk
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    return [Chunk(text=t, source=p.source, page=p.page)
            for p in pages for t in split_text(p.text, size, overlap)]
