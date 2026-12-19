"""LLM-facing layer: tokenizer, sanitisation, transport, embeddings, generation, judging."""

from __future__ import annotations

__all__ = [
    "ABSTENTION_PREFIX",
    "Answer",
    "Completion",
    "EmbeddingProvider",
    "Judge",
    "Judgement",
    "answer_question",
    "get_embedder",
    "get_judge",
    "get_llm_client",
]

from llm.embeddings import EmbeddingProvider, get_embedder
from llm.generate import ABSTENTION_PREFIX, Answer, answer_question
from llm.judge import Judge, Judgement, get_judge
from llm.provider import Completion, get_llm_client
