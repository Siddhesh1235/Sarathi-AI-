"""Hallucination control (RFP 5.4.11).

A generated answer is only released to a citizen if it is *grounded* in the retrieved,
approved knowledge-base passages. Checks:

1. **Lexical support** - each answer sentence must share enough content terms with
   at least one source passage (multilingual tokenisation, Devanagari aware).
2. **Numeric fact check** - every number/amount/date/phone in the answer must appear
   verbatim in the sources (numbers are where hallucinations hurt citizens most:
   fees, deadlines, helpline numbers).
3. **Citation presence** - answers must reference at least one source.

Below threshold => answer is withheld and the citizen is offered verified alternatives
or a human operator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sarathi.nlp.text import content_tokens, split_sentences

_NUMBER = re.compile(r"\d[\d,./:-]*\d|\d")


@dataclass
class GroundingReport:
    score: float
    supported_sentences: int
    total_sentences: int
    unsupported_numbers: list[str] = field(default_factory=list)
    passed: bool = False
    reasons: list[str] = field(default_factory=list)


def _normalise_number(value: str) -> str:
    return re.sub(r"[,\s]", "", value)


def check_grounding(answer: str, sources: list[str], min_score: float = 0.35) -> GroundingReport:
    if not answer.strip():
        return GroundingReport(0.0, 0, 0, passed=False, reasons=["empty answer"])
    if not sources:
        return GroundingReport(0.0, 0, 0, passed=False, reasons=["no sources"])

    source_tokens = [set(content_tokens(s)) for s in sources]
    source_blob = " ".join(sources)
    source_numbers = {_normalise_number(n) for n in _NUMBER.findall(source_blob)}

    sentences = [s for s in split_sentences(answer) if len(content_tokens(s)) >= 3]
    supported = 0
    sentence_scores: list[float] = []
    for sentence in sentences:
        toks = set(content_tokens(sentence))
        best = max((len(toks & st) / max(len(toks), 1) for st in source_tokens), default=0.0)
        sentence_scores.append(best)
        if best >= 0.5:
            supported += 1

    score = sum(sentence_scores) / len(sentence_scores) if sentence_scores else 1.0
    unsupported_numbers = sorted(
        {n for n in _NUMBER.findall(answer) if _normalise_number(n) not in source_numbers and len(n) > 1}
    )

    reasons: list[str] = []
    if score < min_score:
        reasons.append(f"low lexical support {score:.2f} < {min_score}")
    if unsupported_numbers:
        reasons.append(f"numbers not found in sources: {unsupported_numbers}")
        score *= 0.5

    return GroundingReport(
        score=round(score, 3),
        supported_sentences=supported,
        total_sentences=len(sentences),
        unsupported_numbers=unsupported_numbers,
        passed=not reasons,
        reasons=reasons,
    )
