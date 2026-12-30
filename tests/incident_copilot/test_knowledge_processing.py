
import pytest

from incident_copilot.knowledge.chunker import chunk_text
from incident_copilot.knowledge.text_processor import clean_text


def test_clean_text_normalizes_whitespace():
    text = "  High CPU   utilization\r\n\r\n\r\n Troubleshooting  "

    result = clean_text(text)

    assert result == "High CPU utilization\n\nTroubleshooting"


def test_clean_text_normalizes_unicode():
    result = clean_text("cafe\u0301")

    assert result == "café"


def test_clean_text_removes_null_characters():
    result = clean_text("High\x00 CPU")

    assert result == "High CPU"


def test_clean_text_rejects_empty_content():
    with pytest.raises(ValueError):
        clean_text("   \n  ")


def test_clean_text_rejects_non_string():
    with pytest.raises(TypeError):
        clean_text(None)


def test_chunk_text_splits_content():
    text = " ".join(f"word{i}" for i in range(600))

    chunks = chunk_text(text, chunk_size=250, overlap=40)

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 250
    assert len(chunks[1].split()) == 250
    assert len(chunks[2].split()) == 180


def test_chunk_text_preserves_overlap():
    words = [f"word{i}" for i in range(300)]

    chunks = chunk_text(
        " ".join(words),
        chunk_size=250,
        overlap=40,
    )

    first_words = chunks[0].split()
    second_words = chunks[1].split()

    assert first_words[-40:] == second_words[:40]


def test_chunk_text_handles_short_content():
    result = chunk_text("CPU utilization is high")

    assert result == ["CPU utilization is high"]


def test_chunk_text_handles_empty_content():
    assert chunk_text("") == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (100, -1),
        (100, 100),
        (100, 120),
    ],
)
def test_chunk_text_rejects_invalid_parameters(
    chunk_size,
    overlap,
):
    with pytest.raises(ValueError):
        chunk_text(
            "Some document content",
            chunk_size=chunk_size,
            overlap=overlap,
        )
