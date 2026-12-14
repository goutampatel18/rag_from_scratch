
from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel

# Load and process documents
documents = load_documents("data/documents")
cleaned_documents = clean_documents(documents)
chunks = chunk_documents(cleaned_documents)

# Initialize embedding model
embedding_model = EmbeddingModel()

# Generate document embeddings
texts = [chunk["content"] for chunk in chunks]
embeddings = embedding_model.generate_embeddings(texts)

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Data type:", embeddings.dtype)

# Generate query embedding
query = "What is the right to life?"
query_embedding = embedding_model.generate_query_embedding(query)

print("Query embedding shape:", query_embedding.shape)
print("First 10 values:", query_embedding[:10])
