
import faiss
import numpy as np
import pickle
from pathlib import Path


class VectorStore:

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []

    def add_documents(
        self,
        documents: list[dict],
        embeddings: np.ndarray
    ):
        if len(documents) != len(embeddings):
            raise ValueError(
                "Number of documents and embeddings must match."
            )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        if not documents:
            return

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        self.index.add(embeddings)
        self.documents.extend(documents)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index.ntotal != len(self.documents):
            raise RuntimeError("Index and document mapping are inconsistent.")

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension mismatch.")

        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding contains invalid values.")

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            results.append({
                "document": self.documents[index],
                "score": float(score)
            })

        return results

    def save(self, directory: str = "vector_store"):

        directory_path = Path(directory)
        directory_path.mkdir(parents=True, exist_ok=True)

        index_path = directory_path / "faiss.index"
        documents_path = directory_path / "documents.pkl"

        if self.index.ntotal != len(self.documents):
            raise RuntimeError("Index and document mapping are inconsistent.")

        faiss.write_index(self.index, str(index_path))

        with open(documents_path, "wb") as file:
            pickle.dump(self.documents, file)

        print("Vector store saved successfully.")

    @classmethod
    def load(cls, directory: str = "vector_store"):

        directory_path = Path(directory)

        index_path = directory_path / "faiss.index"
        documents_path = directory_path / "documents.pkl"

        if not index_path.exists():
            raise FileNotFoundError("FAISS index not found.")

        if not documents_path.exists():
            raise FileNotFoundError("Documents file not found.")

        index = faiss.read_index(str(index_path))

        with open(documents_path, "rb") as file:
            documents = pickle.load(file)

        if not isinstance(documents, list):
            raise ValueError("Invalid document data.")

        if index.d != 384:
            raise ValueError("Unexpected embedding dimension.")

        if index.ntotal != len(documents):
            raise ValueError("Index and document count mismatch.")

        vector_store = cls(dimension=index.d)

        vector_store.index = index
        vector_store.documents = documents

        print("Vector store loaded successfully.")

        return vector_store
