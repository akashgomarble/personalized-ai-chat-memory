"""Measure memory retrieval on the labelled cases in tests/retrieval_cases.py.

    python scripts/eval_retrieval.py                         # keyword retrieval (offline)
    EMBEDDINGS=openai python scripts/eval_retrieval.py       # keyword + semantic (needs OPENAI_API_KEY)
    EMBEDDINGS=openai python scripts/eval_retrieval.py --sweep   # also print precision/recall per threshold

A retrieved memory is correct if its slot is in the expected set for that question.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.llm.factory import build_embedder  # noqa: E402
from app.memory.extractor import RuleBasedExtractor  # noqa: E402
from app.memory.models import base_key  # noqa: E402
from app.memory.retriever import MemoryRetriever  # noqa: E402
from app.memory.store import MemoryStore  # noqa: E402
from tests.retrieval_cases import QUESTIONS, STATEMENTS  # noqa: E402


def score(retriever: MemoryRetriever) -> tuple[float, float, list[str]]:
    tp = fp = fn = 0
    problems = []
    for question, expected in QUESTIONS:
        got = {base_key(m.key) for m in retriever.retrieve("u", question, []).memories if not m.is_profile}
        tp += len(got & expected)
        fp += len(got - expected)
        fn += len(expected - got)
        if got != expected:
            problems.append(f"  {question!r}: expected {sorted(expected)}, got {sorted(got)}")
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return precision, recall, problems


def main() -> None:
    settings = Settings.from_env()
    embedder = build_embedder(settings)
    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(Database(os.path.join(tmp, "eval.db")), embedder)
        extractor = RuleBasedExtractor()
        for statement in STATEMENTS:
            store.apply("u", "s", extractor.extract(statement))

        mode = "keyword+semantic" if embedder else "keyword only"
        thresholds = [settings.semantic_threshold]
        if "--sweep" in sys.argv and embedder:
            thresholds = [round(0.20 + 0.025 * i, 3) for i in range(13)]
        for t in thresholds:
            p, r, problems = score(MemoryRetriever(store, settings.max_memories, embedder, t))
            label = f"threshold {t:.3f}  " if embedder else ""
            print(f"{mode}  {label}precision {p:.0%}  recall {r:.0%}")
            if len(thresholds) == 1 and problems:
                print("\n".join(problems))
        if embedder is not None:
            print(f"\nembedding calls: {embedder.calls}, tokens: {embedder.tokens}")


if __name__ == "__main__":
    main()
