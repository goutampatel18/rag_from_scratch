
from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.prompt import build_rag_prompt
from src.generator import LLMGenerator


def initialize_rag():

    print("\nInitializing RAG system...")

    # 1. Load documents
    documents = load_documents("data/documents")

    if not documents:
        raise RuntimeError("No PDF documents found.")

    print(f"Loaded {len(documents)} pages.")

    # 2. Clean documents
    cleaned_documents = clean_documents(documents)

    # 3. Chunk documents
    chunks = chunk_documents(cleaned_documents)

    if not chunks:
        raise RuntimeError("No document chunks generated.")

    print(f"Generated {len(chunks)} chunks.")

    # 4. Initialize embedding model
    embedding_model = EmbeddingModel()

    # 5. Generate document embeddings
    texts = [chunk["content"] for chunk in chunks]
    embeddings = embedding_model.generate_embeddings(texts)

    # 6. Initialize vector store
    vector_store = VectorStore(dimension=384)
    vector_store.add_documents(chunks, embeddings)

    # 7. Initialize retriever
    retriever = Retriever(embedding_model, vector_store)

    # 8. Initialize LLM
    generator = LLMGenerator(model="mistral:latest")

    print("\nRAG system is ready!")

    return retriever, generator


def ask_question(query, retriever, generator):

    # Retrieve relevant documents
    results = retriever.retrieve(query, top_k=3)

    if not results:
        return "No relevant information was found."

    # Construct prompt
    prompt = build_rag_prompt(query, results)

    # Generate answer
    answer = generator.generate(
        prompt=prompt,
        temperature=0.2
    )

    return answer


def main():

    retriever, generator = initialize_rag()

    print("\nType 'exit' to stop.")

    while True:

        query = input("\nAsk a question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("Exiting RAG system...")
            break

        if not query:
            print("Please enter a question.")
            continue

        try:
            answer = ask_question(query, retriever, generator)
            print("\nAnswer:\n")
            print(answer)

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()
