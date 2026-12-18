
from pathlib import Path

from src.document_loader import load_documents
from src.text_cleaner import clean_documents
from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.prompt import build_rag_prompt
from src.generator import LLMGenerator
from src.conversation import ConversationMemory
from src.query_rewriter import QueryRewriter


VECTOR_STORE_DIR = "vector_store"
DOCUMENTS_DIR = "data/documents"

EMBEDDING_DIMENSION = 384
TOP_K = 3


def initialize_rag():

    print("\nInitializing RAG system...")

    embedding_model = EmbeddingModel()

    index_path = Path(VECTOR_STORE_DIR) / "faiss.index"
    documents_path = Path(VECTOR_STORE_DIR) / "documents.pkl"

    if index_path.exists() and documents_path.exists():

        print("\nLoading existing vector store...")

        vector_store = VectorStore.load(VECTOR_STORE_DIR)

    else:

        print("\nBuilding a new vector store...")

        documents = load_documents(DOCUMENTS_DIR)

        if not documents:
            raise RuntimeError("No PDF documents found.")

        print(f"Loaded {len(documents)} pages.")

        cleaned_documents = clean_documents(documents)

        print(f"Cleaned documents: {len(cleaned_documents)}")

        chunks = chunk_documents(cleaned_documents)

        if not chunks:
            raise RuntimeError("No document chunks generated.")

        print(f"Generated {len(chunks)} chunks.")

        texts = [chunk["content"] for chunk in chunks]

        embeddings = embedding_model.generate_embeddings(texts)

        vector_store = VectorStore(
            dimension=EMBEDDING_DIMENSION
        )

        vector_store.add_documents(chunks, embeddings)

        vector_store.save(VECTOR_STORE_DIR)

    print(f"Total vectors: {vector_store.index.ntotal}")

    retriever = Retriever(
        embedding_model,
        vector_store
    )

    generator = LLMGenerator(
        model="mistral:latest"
    )

    memory = ConversationMemory(
        max_messages=10
    )

    query_rewriter = QueryRewriter(generator)

    print("\nRAG system is ready!")

    return retriever, generator, memory, query_rewriter


def ask_question(
    query,
    retriever,
    generator,
    memory,
    query_rewriter
):

    history = memory.format_history()

    standalone_query = query_rewriter.rewrite(
        query=query,
        history=history
    )

    print(f"\nRewritten Query: {standalone_query}")

    results = retriever.retrieve(
        standalone_query,
        top_k=TOP_K
    )

    if not results:

        answer = (
            "I could not find sufficient information "
            "in the provided documents."
        )

        print(f"\nAssistant: {answer}")

    else:

        prompt = build_rag_prompt(
            query=query,
            retrieved_documents=results
        )

        print("\nAssistant: ", end="", flush=True)

        answer_chunks = []

        for chunk in generator.generate_stream(
            prompt=prompt,
            temperature=0.2
        ):

            print(chunk, end="", flush=True)

            answer_chunks.append(chunk)

        answer = "".join(answer_chunks)

        print()

    # Save complete conversation after generation finishes.
    memory.add_message(
        role="user",
        content=query
    )

    memory.add_message(
        role="assistant",
        content=answer
    )

    return answer


def main():

    try:

        retriever, generator, memory, query_rewriter = initialize_rag()

        print("\n" + "=" * 50)
        print("       CONVERSATIONAL RAG SYSTEM")
        print("=" * 50)

        print("\nCommands:")
        print("  exit  - Stop the application")
        print("  clear - Clear conversation history")

        while True:

            query = input("\nYou: ").strip()

            if query.lower() in ["exit", "quit"]:

                print("\nExiting RAG system...")
                break

            if query.lower() == "clear":

                memory.clear()

                print("\nConversation history cleared.")
                continue

            if not query:

                print("Please enter a question.")
                continue

            try:

                ask_question(
                    query=query,
                    retriever=retriever,
                    generator=generator,
                    memory=memory,
                    query_rewriter=query_rewriter
                )

            except Exception as error:

                print(f"\nError processing question: {error}")

    except Exception as error:

        print(f"\nFailed to initialize RAG system: {error}")


if __name__ == "__main__":
    main()
