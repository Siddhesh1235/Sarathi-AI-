"""RAG pipeline: query rewrite -> hybrid retrieval -> grounded generation -> verification.

Every answer passes hallucination control (``governance.grounding``) and, when an LLM is
available, an optional LLM fact-check. If the answer cannot be verified it is withheld.
Without an LLM the pipeline degrades gracefully to *extractive* answers (verbatim sentences
from approved KB passages), so citizens always get verified information.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sarathi.core.config import Settings
from sarathi.core.logging import get_logger
from sarathi.governance.grounding import check_grounding
from sarathi.knowledge.service import KnowledgeBaseService, Passage
from sarathi.nlp.text import content_tokens, split_sentences, truncate

log = get_logger(__name__)

LANGUAGE_NAMES = {"mr": "Marathi (मराठी)", "hi": "Hindi (हिंदी)", "en": "English"}


@dataclass
class RAGAnswer:
    text: str
    sources: list[Passage] = field(default_factory=list)
    grounded: bool = False
    grounding_score: float | None = None
    method: str = "none"  # llm | extractive | none

    @property
    def found(self) -> bool:
        return bool(self.text) and self.method != "none"


class RAGPipeline:
    def __init__(self, kb: KnowledgeBaseService, gateway, settings: Settings, min_relevance: float | None = None,
                 llm_fact_check: bool = True):
        self.kb = kb
        self.gateway = gateway
        self.settings = settings
        self.min_relevance = settings.rag_min_relevance if min_relevance is None else min_relevance
        self.llm_fact_check = llm_fact_check

    async def _rewrite(self, question: str, history: str) -> str:
        # A first message has nothing to resolve against, so skip the LLM call (token budget).
        # Hybrid retrieval already searches native-language keyword aliases.
        if not (self.gateway and self.gateway.enabled) or not history.strip() or history.strip() == "-":
            return question
        try:
            resp = await self.gateway.run_prompt("query_rewrite", question=question, history=history or "-")
            return resp.json().get("query") or question
        except Exception:
            log.warning("query rewrite failed", exc_info=True)
            return question

    async def retrieve(self, question: str, history: str = "", filters: dict | None = None) -> list[Passage]:
        query = await self._rewrite(question, history)
        passages = await self.kb.search(query, filters=filters)
        if query != question:  # also search the original wording (native-language keyword aliases)
            extra = await self.kb.search(question, filters=filters)
            known = {p.chunk_id for p in passages}
            passages += [p for p in extra if p.chunk_id not in known]
        # RRF gives recall; final order and the "no answer" gate use calibrated relevance.
        passages.sort(key=lambda p: p.score, reverse=True)
        return [p for p in passages if p.score >= self.min_relevance][: self.settings.rag_top_k]

    async def answer(self, question: str, language: str, history: str = "",
                     filters: dict | None = None) -> RAGAnswer:
        passages = await self.retrieve(question, history, filters)
        if not passages:
            return RAGAnswer(text="", method="none")
        if self.gateway and self.gateway.enabled:
            result = await self._generate(question, language, history, passages)
            if result.found:
                return result
            # fall through to extractive answer if generation was withheld
        return self._extractive(question, passages)

    async def _generate(self, question: str, language: str, history: str, passages: list[Passage]) -> RAGAnswer:
        sources = "\n\n".join(f"[{i + 1}] {p.title}\n{p.text}" for i, p in enumerate(passages))
        try:
            resp = await self.gateway.run_prompt("rag_answer", sources=sources, question=question,
                                                 history=history or "-",
                                                 language_name=LANGUAGE_NAMES.get(language, "English"))
        except Exception:
            log.warning("RAG generation failed", exc_info=True)
            return RAGAnswer(text="", method="none")
        text = resp.text.strip()
        if not text or "NO_ANSWER" in text:
            return RAGAnswer(text="", sources=passages, method="none")

        # Layer 1 - deterministic check. Numbers must always be verbatim in the sources.
        report = check_grounding(text, [p.text for p in passages], self.settings.grounding_min_score)
        score = report.score
        numbers_ok = not report.unsupported_numbers
        # Lexical overlap is only meaningful when answer & sources share a language; a Marathi
        # answer from English sources is judged by the LLM fact-checker instead.
        cross_lingual = language != "en"
        passed = report.passed or (cross_lingual and numbers_ok)

        # Layer 2 - LLM fact-check (can only veto, or confirm cross-lingual answers).
        if self.llm_fact_check:
            try:
                judge = (await self.gateway.run_prompt("grounding_judge", sources=sources, answer=text)).json()
                if not judge.get("supported", False):
                    passed = False
                    score = min(score, float(judge.get("score", 0.0)))
                elif cross_lingual and numbers_ok:
                    score = max(score, float(judge.get("score", 0.7)))
            except Exception:
                log.warning("grounding judge failed; relying on deterministic check", exc_info=True)
                passed = report.passed  # without the judge, cross-lingual answers are not trusted
        score = round(score, 3)
        if not passed:
            log.info("answer withheld by hallucination control: %s", report.reasons)
            return RAGAnswer(text="", sources=passages, grounded=False, grounding_score=score, method="none")
        return RAGAnswer(text=text, sources=passages, grounded=True, grounding_score=score, method="llm")

    def _extractive(self, question: str, passages: list[Passage]) -> RAGAnswer:
        q = set(content_tokens(question))
        top = passages[0]
        sentences = split_sentences(top.text.split("\n", 1)[-1])
        scored = sorted(((len(q & set(content_tokens(s))), i, s) for i, s in enumerate(sentences)), reverse=True)
        picked = sorted(scored[:4], key=lambda t: t[1]) if scored and scored[0][0] > 0 else \
            [(0, i, s) for i, s in enumerate(sentences[:4])]
        body = "\n".join(f"• {s}" for _, _, s in picked)
        text = truncate(f"*{top.title}*\n{body}", 1200)
        return RAGAnswer(text=text, sources=[top], grounded=True, grounding_score=1.0, method="extractive")
