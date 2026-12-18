
class QueryRewriter:

    def __init__(self, generator):
        self.generator = generator

    def rewrite(self, query: str, history: str) -> str:

        if not history.strip():
            return query

        prompt = f"""
You are a query rewriting assistant.

Rewrite the latest user question into a standalone
question using the conversation history.

Rules:
1. Preserve the original intent.
2. Resolve pronouns and references using history.
3. Do not answer the question.
4. Do not invent missing information.
5. If the question is already standalone, return it unchanged.
6. Return only the rewritten question.

Conversation History:
{history}

Latest User Question:
{query}

Standalone Question:
"""

        rewritten_query = self.generator.generate(
            prompt,
            temperature=0.0
        )

        return rewritten_query.strip()
