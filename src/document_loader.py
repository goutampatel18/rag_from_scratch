
import fitz
from pathlib import Path


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF and return page-level
    document records with source metadata.
    """

    documents = []

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {file_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    with fitz.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            if not text.strip():
                continue

            documents.append({
                "content": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number
                }
            })

    return documents


def load_documents(directory: str) -> list[dict]:
    """
    Load all PDF files from a directory.
    """

    all_documents = []

    directory_path = Path(directory)

    if not directory_path.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    pdf_files = sorted(directory_path.glob("*.pdf"))

    for pdf_file in pdf_files:

        try:
            documents = load_pdf(str(pdf_file))

            all_documents.extend(documents)

            print(
                f"Loaded {pdf_file.name}: "
                f"{len(documents)} pages"
            )

        except Exception as e:
            print(f"Failed to load {pdf_file.name}: {e}")

    return all_documents
