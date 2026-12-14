
import ollama


class LLMGenerator:

    def __init__(self, model: str = "mistral:latest"):
        self.model = model

    def generate(
        self,
        prompt: str,
        temperature: float = 0.2
    ) -> str:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": temperature
            }
        )

        return response["message"]["content"].strip()
