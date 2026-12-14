
import faiss
import numpy as np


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

        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        if not documents:
            return

        embeddings = np.ascontiguousarray(
            embeddings, dtype=np.float32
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

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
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
