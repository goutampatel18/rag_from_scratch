
from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.prompt import build_rag_prompt

# Load and process documents
documents = load_documents("data/documents")
cleaned_documents = clean_documents(documents)
chunks = chunk_documents(cleaned_documents)

# Generate embeddings
embedding_model = EmbeddingModel()
texts = [chunk["content"] for chunk in chunks]
embeddings = embedding_model.generate_embeddings(texts)

# Build vector store
vector_store = VectorStore(dimension=384)
vector_store.add_documents(chunks, embeddings)

# Retrieve context
retriever = Retriever(embedding_model, vector_store)

query = "What is the right to life?"
results = retriever.retrieve(query, top_k=3)

# Build prompt
prompt = build_rag_prompt(query, results)

print(prompt)
