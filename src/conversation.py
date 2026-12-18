
class ConversationMemory:

    def __init__(self, max_messages: int = 10):
        self.history = []
        self.max_messages = max_messages

    def add_message(self, role: str, content: str):

        if role not in ["user", "assistant"]:
            raise ValueError("Invalid message role.")

        if not content or not content.strip():
            raise ValueError("Message cannot be empty.")

        self.history.append({
            "role": role,
            "content": content
        })

        # Keep only the latest messages
        self.history = self.history[-self.max_messages:]

    def get_history(self) -> list[dict]:
        return self.history.copy()

    def clear(self):
        self.history.clear()

    def format_history(self) -> str:

        formatted = []

        for message in self.history:
            role = message["role"].upper()
            content = message["content"]

            formatted.append(f"{role}: {content}")

        return "\n".join(formatted)
