
from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents

documents = load_documents("data/documents")

cleaned_documents = clean_documents(documents)

chunked_documents = chunk_documents(
    cleaned_documents,
    chunk_size=1000,
    chunk_overlap=150
)

print("Original pages:", len(cleaned_documents))
print("Total chunks:", len(chunked_documents))

for chunk in chunked_documents[:3]:
    print("\n-------------------------")
    print("Metadata:", chunk["metadata"])
    print("Content:")
    print(chunk["content"])
