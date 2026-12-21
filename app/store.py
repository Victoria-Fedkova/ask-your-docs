"""A small persistent vector store: cosine similarity over a numpy matrix.

Good for thousands of chunks. For millions, swap in pgvector, Qdrant or Chroma behind
the same `add` / `search` interface.
"""

import json
import os
import tempfile
import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import IO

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
            self.chunks = [*self.chunks, *chunks]  # new list: readers keep their snapshot
            self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
            self._save()

    def search(self, query: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        with self._lock:  # read chunks and vectors as one consistent snapshot
            chunks, vectors = self.chunks, self.vectors
        if vectors is None or not chunks:
            return []
        scores = vectors @ query.reshape(-1)
        top = np.argsort(-scores)[:k]
        return [(chunks[i], float(scores[i])) for i in top]

    def sources(self) -> dict[str, int]:
        with self._lock:
            chunks = self.chunks
        counts: dict[str, int] = {}
        for c in chunks:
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
    def _paths(self, data_dir: Path) -> tuple[Path, Path]:
        return data_dir / "chunks.json", data_dir / "vectors.npy"

    def _save(self) -> None:
        """Write both files atomically, so a crash mid-save never leaves a half-written index."""
        if not self.data_dir:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        meta, vec = self._paths(self.data_dir)
        if self.vectors is None:
            vec.unlink(missing_ok=True)
        else:
            _atomic_write(vec, lambda f: np.save(f, self.vectors))
        _atomic_write(meta, lambda f: f.write(json.dumps([asdict(c) for c in self.chunks]).encode()))

    def _load(self) -> None:
        assert self.data_dir is not None
        meta, vec = self._paths(self.data_dir)
        if meta.exists() and vec.exists():
            chunks = [Chunk(**c) for c in json.loads(meta.read_text())]
            vectors = np.load(vec)
            if len(chunks) != len(vectors):
                raise ValueError(
                    f"Index in {self.data_dir} is inconsistent: "
                    f"{len(chunks)} chunks, {len(vectors)} vectors. Re-ingest the documents."
                )
            self.chunks, self.vectors = chunks, vectors


def _atomic_write(path: Path, write: Callable[[IO[bytes]], object]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
