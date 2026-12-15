
from src.vector_store import VectorStore
from src.embeddings import EmbeddingModel

# Initialize embedding model
embedding_model = EmbeddingModel()

# Sample documents
documents = [
    {
        "content": "Python is a programming language.",
        "metadata": {"source": "python.txt", "page": 1}
    },
    {
        "content": "Machine learning is a branch of artificial intelligence.",
        "metadata": {"source": "ml.txt", "page": 1}
    }
]

# Generate embeddings
texts = [doc["content"] for doc in documents]
embeddings = embedding_model.generate_embeddings(texts)

# Create and populate vector store
vector_store = VectorStore(dimension=384)
vector_store.add_documents(documents, embeddings)

# Save vector store
vector_store.save()

# Load vector store
loaded_store = VectorStore.load()

# Search using loaded index
query = "What is machine learning?"
query_embedding = embedding_model.generate_query_embedding(query)

results = loaded_store.search(query_embedding, top_k=2)

# Display results
for result in results:
    print("\nScore:", result["score"])
    print("Content:", result["document"]["content"])
    print("Metadata:", result["document"]["metadata"])
