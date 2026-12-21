import pytest

from app.chunking import chunk_pages, split_text
from app.loaders import Page


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", 100, 10) == ["Hello world."]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, 200, 40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share some text because of the overlap
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_prefers_paragraph_breaks():
    text = "A" * 150 + "\n\n" + "B" * 150
    assert split_text(text, 200, 20)[0] == "A" * 150


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("x", 10, 10)


def test_chunk_pages_keeps_page_numbers():
    chunks = chunk_pages([Page("one", "a.pdf", 1), Page("two", "a.pdf", 2)], 100, 10)
    assert [(c.text, c.page) for c in chunks] == [("one", 1), ("two", 2)]
