
import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Clean extracted document text while preserving
    meaningful paragraphs and punctuation.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # 1. Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Remove null characters
    text = text.replace("\x00", "")

    # 3. Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # 4. Normalize spaces and tabs within lines
    text = re.sub(r"[ \t]+", " ", text)

    # 5. Remove trailing spaces from each line
    lines = [
        line.strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # 6. Remove standalone page-number markers
    text = re.sub(
        r"(?im)^\s*page\s+\d+\s*$",
        "",
        text
    )

    # 7. Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_documents(documents: list[dict]) -> list[dict]:
    """
    Clean document contents while preserving metadata.
    """

    cleaned_documents = []

    for document in documents:

        cleaned_content = clean_text(
            document["content"]
        )

        if not cleaned_content:
            continue

        cleaned_documents.append({
            "content": cleaned_content,
            "metadata": document["metadata"].copy()
        })

    return cleaned_documents
