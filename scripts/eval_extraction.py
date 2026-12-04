"""Measure the memory extractor on the labelled cases in tests/extraction_cases.py.

    python scripts/eval_extraction.py                                   # rule-based extractor
    LLM_PROVIDER=openai python scripts/eval_extraction.py --llm         # LLM extractor (needs OPENAI_API_KEY)

Precision = of the facts we stored, how many were right (false positives hurt it).
Recall    = of the facts we should have stored, how many we got (misses hurt it).
Rules are scored on key AND value. The LLM phrases values its own way, so with --llm
a fact counts as right when the slot (career_goal, interest, ...) matches.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import Settings  # noqa: E402
from app.llm.factory import build_llm  # noqa: E402
from app.memory.extractor import LLMExtractor, RuleBasedExtractor  # noqa: E402
from app.memory.models import base_key  # noqa: E402
from tests.extraction_cases import SHOULD_IGNORE, SHOULD_STORE, expected_keys  # noqa: E402


def main() -> None:
    use_llm = "--llm" in sys.argv
    llm = build_llm(Settings.from_env()) if use_llm else None
    extractor = LLMExtractor(llm) if llm else RuleBasedExtractor()
    cases = SHOULD_STORE + [(m, {}) for m in SHOULD_IGNORE]
    true_pos = false_pos = false_neg = 0
    problems: list[str] = []

    for message, expected in cases:
        got = {c.key: c.value for c in extractor.extract(message) if not c.retract}
        if use_llm:  # slot-level: the LLM words values differently
            exp = {base_key(k) for k in expected}
            out = {base_key(k) for k in got}
        else:
            exp = set(expected_keys(expected).items())
            out = set(got.items())
        true_pos += len(exp & out)
        false_pos += len(out - exp)
        false_neg += len(exp - out)
        if exp != out:
            problems.append(f"  {message!r}\n    expected {sorted(exp)}\n    got      {sorted(out)}")

    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 1.0
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 1.0
    print(f"cases: {len(cases)}  ({len(SHOULD_STORE)} should store, {len(SHOULD_IGNORE)} should ignore)")
    print(f"precision: {precision:.1%}   recall: {recall:.1%}")
    print(f"false positives: {false_pos}   misses: {false_neg}")
    if problems:
        print("\nmismatches:")
        print("\n".join(problems))
    providers = [p for p in getattr(llm, "_providers", []) if isinstance(getattr(p, "calls", None), int)]
    if providers:
        print(f"\nLLM calls: {sum(p.calls for p in providers)}, prompt tokens: "
              f"{sum(p.prompt_tokens for p in providers)}, completion tokens: {sum(p.completion_tokens for p in providers)}")


if __name__ == "__main__":
    main()
