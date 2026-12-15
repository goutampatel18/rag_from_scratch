
from pathlib import Path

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

    index_path = Path("vector_store/faiss.index")
    documents_path = Path("vector_store/documents.pkl")

    embedding_model = EmbeddingModel()

    # Check whether saved vector store exists
    if index_path.exists() and documents_path.exists():

        print("Loading existing vector store...")

        vector_store = VectorStore.load("vector_store")

    else:

        print("No saved vector store found. Building a new one...")

        documents = load_documents("data/documents")

        if not documents:
            raise RuntimeError("No PDF documents found.")

        print(f"Loaded {len(documents)} pages.")

        cleaned_documents = clean_documents(documents)

        chunks = chunk_documents(cleaned_documents)

        if not chunks:
            raise RuntimeError("No document chunks generated.")

        print(f"Generated {len(chunks)} chunks.")

        texts = [chunk["content"] for chunk in chunks]

        embeddings = embedding_model.generate_embeddings(texts)

        vector_store = VectorStore(dimension=384)

        vector_store.add_documents(chunks, embeddings)

        # Save for future startups
        vector_store.save("vector_store")

    retriever = Retriever(
        embedding_model,
        vector_store
    )

    generator = LLMGenerator(model="mistral:latest")

    print("\nRAG system is ready!")

    return retriever, generator


def ask_question(query, retriever, generator):

    results = retriever.retrieve(query, top_k=3)

    if not results:
        return "No relevant information was found."

    prompt = build_rag_prompt(query, results)

    return generator.generate(
        prompt=prompt,
        temperature=0.2
    )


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
