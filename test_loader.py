
from src.document_loader import load_documents


documents = load_documents("data/documents")

print("\nTotal pages loaded:", len(documents))

if documents:
    print("\nFirst document:")
    print(documents[0]["metadata"])

    print("\nExtracted text:")
    print(documents[0]["content"][:5000])
