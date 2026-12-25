"""Print the Groq models available to your API key.

    python -m app.utils.list_models
"""
from app.agent.llm import get_client

if __name__ == "__main__":
    for model in sorted(get_client().models.list().data, key=lambda m: m.id):
        print(model.id)
