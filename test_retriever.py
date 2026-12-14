
from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever

# 1. Load documents
documents = load_documents("data/documents")
cleaned_documents = clean_documents(documents)
chunks = chunk_documents(cleaned_documents)

# 2. Initialize embedding model
embedding_model = EmbeddingModel()

# 3. Generate document embeddings
texts = [chunk["content"] for chunk in chunks]
embeddings = embedding_model.generate_embeddings(texts)

# 4. Initialize vector store
vector_store = VectorStore(dimension=384)
vector_store.add_documents(chunks, embeddings)

# 5. Initialize retriever
retriever = Retriever(
    embedding_model=embedding_model,
    vector_store=vector_store
)

# 6. Retrieve relevant chunks
query = "What is the right to life?"

results = retriever.retrieve(
    query=query,
    top_k=3
)

# 7. Display results
for i, result in enumerate(results, start=1):
    document = result["document"]

    print(f"\nResult {i}")
    print("Similarity:", round(result["score"], 4))
    print("Source:", document["metadata"]["source"])
    print("Page:", document["metadata"]["page"])
    print("Content:", document["content"][:300])
