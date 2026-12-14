
from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore

# 1. Load and process documents
documents = load_documents("data/documents")
cleaned_documents = clean_documents(documents)
chunks = chunk_documents(cleaned_documents)

# 2. Generate embeddings
embedding_model = EmbeddingModel()

texts = [chunk["content"] for chunk in chunks]
embeddings = embedding_model.generate_embeddings(texts)

# 3. Create vector store
vector_store = VectorStore(dimension=384)

# 4. Store document embeddings
vector_store.add_documents(chunks, embeddings)

print("Stored vectors:", vector_store.index.ntotal)

# 5. Search
query = "vector search ?"
query_embedding = embedding_model.generate_query_embedding(query)

results = vector_store.search(
    query_embedding=query_embedding,
    top_k=3
)

# 6. Display results
for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Score:", round(result["score"], 4))
    print("Metadata:", result["document"]["metadata"])
    print("Content:", result["document"]["content"][:300])
