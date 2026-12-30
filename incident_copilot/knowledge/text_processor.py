
import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize and clean document text before chunking."""

    if not isinstance(text, str):
        raise TypeError("Document content must be a string")

    # Normalize Unicode representations.
    text = unicodedata.normalize("NFKC", text)

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove trailing whitespace from individual lines.
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse repeated horizontal whitespace.
    text = re.sub(r"[ \t]{2,}", " ", text)

    text = text.strip()

    if not text:
        raise ValueError("Document content cannot be empty")

    return text
