"""A small persistent vector store: cosine similarity over a numpy matrix.

Good for thousands of chunks. For millions, swap in pgvector, Qdrant or Chroma behind
the same `add` / `search` interface.
"""
import json
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self._lock = threading.Lock()
        if data_dir:
            self._load()

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        with self._lock:
            self.chunks.extend(chunks)
            self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
            self._save()

    def search(self, query: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self.vectors is None or not self.chunks:
            return []
        scores = self.vectors @ query.reshape(-1)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.source] = counts.get(c.source, 0) + 1
        return counts

    def remove_source(self, source: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self.chunks) if c.source != source]
            removed = len(self.chunks) - len(keep)
            self.chunks = [self.chunks[i] for i in keep]
            self.vectors = self.vectors[keep] if keep and self.vectors is not None else None
            self._save()
            return removed

    def clear(self) -> None:
        with self._lock:
            self.chunks, self.vectors = [], None
            self._save()

    # persistence
    def _paths(self):
        return self.data_dir / "chunks.json", self.data_dir / "vectors.npy"

    def _save(self) -> None:
        if not self.data_dir:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        meta, vec = self._paths()
        meta.write_text(json.dumps([asdict(c) for c in self.chunks]))
        if self.vectors is None:
            vec.unlink(missing_ok=True)
        else:
            np.save(vec, self.vectors)

    def _load(self) -> None:
        meta, vec = self._paths()
        if meta.exists() and vec.exists():
            self.chunks = [Chunk(**c) for c in json.loads(meta.read_text())]
            self.vectors = np.load(vec)
