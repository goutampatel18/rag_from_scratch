
from pathlib import Path
import faiss
import pickle

store_path = Path("vector_store")

index_path = store_path / "faiss.index"
documents_path = store_path / "documents.pkl"

print("Vector Store Location:", store_path.resolve())

if index_path.exists():

    index = faiss.read_index(str(index_path))

    print("\nFAISS Index:")
    print("Dimensions:", index.d)
    print("Total vectors:", index.ntotal)

else:
    print("\nFAISS index not found.")

if documents_path.exists():

    # Only load trusted pickle files created by your application.
    with open(documents_path, "rb") as file:
        documents = pickle.load(file)

    print("\nDocuments:")
    print("Total chunks:", len(documents))

else:
    print("\nDocuments file not found.")


keywords = [
    "WebKorps",
    "Associate Software Engineer",
    "ManufactureHub",
    "Professional Experience"
]

for keyword in keywords:

    matches = [
        doc for doc in documents
        if keyword.lower() in doc["content"].lower()
    ]

    print(f"\n{keyword}: {len(matches)} matches")

    for doc in matches:
        print("Metadata:", doc["metadata"])
        print("Content:", doc["content"][:1000])