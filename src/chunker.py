
def split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n")
        if paragraph.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        # Split paragraphs that are larger than chunk_size
        if len(paragraph) > chunk_size:

            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            start = 0

            while start < len(paragraph):
                end = start + chunk_size
                piece = paragraph[start:end]

                if piece:
                    chunks.append(piece)

                start += chunk_size - chunk_overlap

            continue

        # Add paragraph if it fits
        candidate = (
            current_chunk + "\n" + paragraph
            if current_chunk else paragraph
        )

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)

            # Carry some previous context into the next chunk
            overlap = current_chunk[-chunk_overlap:] if current_chunk else ""
            current_chunk = (
                overlap + "\n" + paragraph if overlap else paragraph
            )

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[dict]:

    chunked_documents = []

    for document in documents:

        chunks = split_text(
            document["content"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for index, chunk in enumerate(chunks):

            chunked_documents.append({
                "content": chunk,
                "metadata": {
                    **document["metadata"],
                    "chunk_index": index,
                    "chunk_id": (
                        f'{document["metadata"]["source"]}_'
                        f'{document["metadata"]["page"]}_{index}'
                    )
                }
            })

    return chunked_documents
