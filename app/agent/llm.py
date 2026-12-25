"""Thin wrapper around the Groq client so nodes don't repeat boilerplate."""
from functools import lru_cache

from groq import Groq

from app import config


@lru_cache(maxsize=1)
def get_client() -> Groq:
    return Groq(api_key=config.require("GROQ_API_KEY", config.GROQ_API_KEY))


def chat(messages: list[dict], temperature: float = 0) -> str:
    response = get_client().chat.completions.create(
        model=config.require("GROQ_MODEL", config.GROQ_MODEL),
        temperature=temperature,
        messages=messages,
    )
    return (response.choices[0].message.content or "").strip()
