
from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.prompt import build_rag_prompt
from src.generator import LLMGenerator


# 1. Load documents
documents = load_documents("data/documents")
cleaned_documents = clean_documents(documents)
chunks = chunk_documents(cleaned_documents)

if not chunks:
    raise RuntimeError("No document chunks found.")

# 2. Generate embeddings
embedding_model = EmbeddingModel()

texts = [chunk["content"] for chunk in chunks]
embeddings = embedding_model.generate_embeddings(texts)

# 3. Initialize vector store
vector_store = VectorStore(dimension=384)
vector_store.add_documents(chunks, embeddings)

# 4. Initialize retriever
retriever = Retriever(embedding_model, vector_store)

# 5. Ask a question
query = "荃者所以在鱼?"

# 6. Retrieve relevant chunks
results = retriever.retrieve(query, top_k=3)

if not results:
    print("No relevant documents found.")
else:
    # 7. Construct prompt
    prompt = build_rag_prompt(query, results)

    # 8. Generate answer
    generator = LLMGenerator(model="mistral:latest")

    answer = generator.generate(
        prompt=prompt,
        temperature=0.2
    )

    print("\nQuestion:", query)
    print("\nAnswer:\n", answer)
