
class Retriever:

    def __init__(
        self,
        embedding_model,
        vector_store,
        similarity_threshold: float = 0.35
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        query_embedding = (
            self.embedding_model.generate_query_embedding(query)
        )

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        # Keep only documents that pass the threshold.
        filtered_results = [
            result
            for result in results
            if result["score"] >= self.similarity_threshold
        ]

        return filtered_results
