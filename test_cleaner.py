
from src.document_loader import load_documents
from src.text_cleaner import clean_documents


documents = load_documents("data/documents")

cleaned_documents = clean_documents(documents)

print("Original pages:", len(documents))
print("Cleaned pages:", len(cleaned_documents))

if cleaned_documents:
    print("\nMetadata:")
    print(cleaned_documents[0]["metadata"])

    print("\nCleaned content:")
    print(cleaned_documents[0]["content"][:500])
