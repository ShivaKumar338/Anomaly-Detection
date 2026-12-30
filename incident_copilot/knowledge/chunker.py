
def chunk_text(
    text: str,
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[str]:
    """Split text into overlapping word-based chunks."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks
