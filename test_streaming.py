
from src.generator import LLMGenerator

generator = LLMGenerator(
    model="mistral:latest"
)

prompt = """
Explain Retrieval-Augmented Generation
in simple terms with an example.
"""

print("\nAssistant: ", end="", flush=True)

for chunk in generator.generate_stream(prompt):

    print(chunk, end="", flush=True)

print("\n")
