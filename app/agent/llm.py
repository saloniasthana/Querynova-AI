"""Thin wrapper around the Groq client so nodes don't repeat boilerplate."""
from functools import lru_cache

from groq import Groq

from app import config

# Token usage of every call in this process - read by the eval script
USAGE: list[dict] = []


@lru_cache(maxsize=1)
def get_client() -> Groq:
    # max_retries: the SDK backs off and retries on rate limits (HTTP 429)
    return Groq(api_key=config.require("GROQ_API_KEY", config.GROQ_API_KEY), max_retries=5)


def chat(messages: list[dict], temperature: float = 0) -> str:
    response = get_client().chat.completions.create(
        model=config.require("GROQ_MODEL", config.GROQ_MODEL),
        temperature=temperature,
        messages=messages,
    )
    if response.usage:
        USAGE.append({"prompt": response.usage.prompt_tokens,
                      "completion": response.usage.completion_tokens})
    return (response.choices[0].message.content or "").strip()
