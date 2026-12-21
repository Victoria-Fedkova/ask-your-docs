from types import SimpleNamespace

import numpy as np

from app.llm import OpenAIProvider, build_prompt
from app.loaders import Page
from app.store import VectorStore


def test_retrieves_the_relevant_chunk(service):
    service.ingest([Page("Our office is in Lisbon and opens at 9am.", "about.txt")])
    service.ingest([Page("Refunds are processed within 14 days of the request.", "policy.txt")])
    result = service.ask("How many days do refunds take?")
    assert result.sources[0].source == "policy.txt"
    assert "14 days" in result.answer


def test_no_match_returns_not_found(service):
    service.ingest([Page("Bananas are yellow.", "fruit.txt")])
    result = service.ask("quantum chromodynamics lattice")
    assert result.sources == [] and "could not find" in result.answer


def test_reingest_replaces_source(service):
    service.ingest([Page("old text", "a.txt")])
    service.ingest([Page("new text", "a.txt")])
    assert service.store.sources() == {"a.txt": 1}


def test_store_persists_to_disk(service, tmp_path):
    service.ingest([Page("Persistent fact about llamas.", "l.txt")])
    reopened = VectorStore(tmp_path)
    assert len(reopened) == 1 and reopened.chunks[0].source == "l.txt"


def test_openai_provider_with_fake_client():
    calls = {}

    def create_embeddings(model, input):
        calls["embed_model"] = model
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0]) for _ in input])

    def create_chat(model, messages, temperature):
        calls["chat"] = messages
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" It is 42 [1]. "))])

    fake = SimpleNamespace(embeddings=SimpleNamespace(create=create_embeddings),
                           chat=SimpleNamespace(completions=SimpleNamespace(create=create_chat)))
    p = OpenAIProvider("key", "chat-m", "embed-m", client=fake)
    vecs = p.embed(["a", "b"])
    assert np.allclose(vecs, [[0.6, 0.8], [0.6, 0.8]]) and calls["embed_model"] == "embed-m"
    assert p.answer("q?", ["ctx"]) == "It is 42 [1]."
    assert calls["chat"][1]["content"] == build_prompt("q?", ["ctx"])


def test_saves_leave_no_temp_files(service, tmp_path):
    service.ingest([Page("one", "a.txt")])
    service.store.remove_source("a.txt")
    service.ingest([Page("two", "b.txt")])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chunks.json", "vectors.npy"]


def test_inconsistent_index_fails_loudly(service, tmp_path):
    import pytest

    service.ingest([Page("Persistent fact.", "l.txt")])
    np.save(tmp_path / "vectors.npy", np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="inconsistent"):
        VectorStore(tmp_path)
