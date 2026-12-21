"""Ingest documents and answer questions over them."""

from dataclasses import dataclass

from .chunking import chunk_pages
from .llm import Provider
from .loaders import Page
from .store import VectorStore


@dataclass
class Source:
    n: int
    source: str
    page: int | None
    score: float
    excerpt: str


@dataclass
class Answer:
    answer: str
    sources: list[Source]


class RagService:
    def __init__(
        self,
        provider: Provider,
        store: VectorStore,
        chunk_size: int,
        chunk_overlap: int,
        top_k: int,
        min_score: float = 0.05,
    ):
        self.provider = provider
        self.store = store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.min_score = min_score

    def ingest(self, pages: list[Page]) -> int:
        source = pages[0].source
        if source in self.store.sources():  # re-uploading replaces the old copy
            self.store.remove_source(source)
        chunks = chunk_pages(pages, self.chunk_size, self.chunk_overlap)
        vectors = self.provider.embed([c.text for c in chunks])
        self.store.add(chunks, vectors)
        return len(chunks)

    def ask(self, question: str) -> Answer:
        query = self.provider.embed([question])[0]
        hits = [(c, s) for c, s in self.store.search(query, self.top_k) if s >= self.min_score]
        if not hits:
            return Answer("I could not find this in the uploaded documents.", [])
        text = self.provider.answer(question, [c.text for c, _ in hits])
        sources = [
            Source(n=i, source=c.source, page=c.page, score=round(s, 3), excerpt=c.text[:240])
            for i, (c, s) in enumerate(hits, start=1)
        ]
        return Answer(text, sources)
