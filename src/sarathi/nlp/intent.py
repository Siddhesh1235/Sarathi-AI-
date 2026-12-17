"""Hybrid intent detection (RFP 5.4.2 B).

Three layers, cheapest first:
1. **Rules** - identifier patterns and configured multilingual keywords.
2. **Semantic** - embedding similarity against configured example utterances.
3. **LLM** - structured classification via the ``intent_classification`` prompt, invoked only
   when layers 1+2 are not confident (keeps cost/latency low at citizen scale).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from sarathi.core.config import CONFIG_DIR
from sarathi.core.logging import get_logger
from sarathi.llm.embeddings import Embedder
from sarathi.nlp.entities import Entities
from sarathi.nlp.text import DEVANAGARI, normalize

log = get_logger(__name__)


@dataclass
class IntentResult:
    intent: str
    confidence: float
    method: str
    candidates: dict[str, float] = field(default_factory=dict)


@dataclass
class IntentDef:
    id: str
    description: str
    keywords: list[str]
    examples: list[str]
    keyword_patterns: list[re.Pattern[str]] = field(default_factory=list)


class IntentClassifier:
    def __init__(self, embedder: Embedder, gateway=None, taxonomy_path: Path | None = None,
                 min_confidence: float = 0.55):
        self.embedder = embedder
        self.gateway = gateway
        self.min_confidence = min_confidence
        path = taxonomy_path or CONFIG_DIR / "taxonomy" / "intents.yaml"
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)["intents"]
        self.intents: dict[str, IntentDef] = {}
        for intent_id, spec in raw.items():
            kws = [str(k) for k in spec.get("keywords", [])]
            self.intents[intent_id] = IntentDef(intent_id, spec.get("description", ""), kws,
                                                [str(e) for e in spec.get("examples", [])],
                                                [self._kw_pattern(k) for k in kws])
        self._example_matrix: np.ndarray | None = None
        self._example_labels: list[str] = []

    @staticmethod
    def _kw_pattern(keyword: str) -> re.Pattern[str]:
        kw = normalize(keyword)
        if DEVANAGARI.search(kw):
            return re.compile(re.escape(kw))  # substring: matches inflected Marathi forms (तक्रारीची)
        return re.compile(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])")

    async def warmup(self) -> None:
        texts, labels = [], []
        for intent in self.intents.values():
            for ex in intent.examples:
                texts.append(ex)
                labels.append(intent.id)
        self._example_matrix = await self.embedder.embed(texts)
        self._example_labels = labels

    def _rule_scores(self, text: str) -> dict[str, float]:
        norm = normalize(text)
        scores: dict[str, float] = {}
        for intent in self.intents.values():
            hits = sum(1 for p in intent.keyword_patterns if p.search(norm))
            if hits:
                scores[intent.id] = min(1.0, 0.5 + 0.2 * hits)
        return scores

    async def _semantic_scores(self, text: str) -> dict[str, float]:
        if self._example_matrix is None:
            await self.warmup()
        vec = await self.embedder.embed_one(text)
        sims = self._example_matrix @ vec
        scores: dict[str, float] = {}
        for label, sim in zip(self._example_labels, sims, strict=True):
            scores[label] = max(scores.get(label, 0.0), float(sim))
        return scores

    async def classify(self, text: str, entities: Entities | None = None, history: str = "") -> IntentResult:
        entities = entities or Entities()
        norm = normalize(text)

        # Identifier-driven shortcuts (deterministic and precise).
        if entities.get("grievance_id"):
            return IntentResult("grievance_status", 0.95, "rules:id")
        if entities.get("application_number"):
            return IntentResult("application_status", 0.92, "rules:id")
        if len(norm) <= 2 and not norm.isdigit():
            return IntentResult("greeting", 0.6, "rules:short")

        rules = self._rule_scores(text)
        semantic = await self._semantic_scores(text)
        combined: dict[str, float] = {}
        for intent_id in self.intents:
            r, s = rules.get(intent_id, 0.0), semantic.get(intent_id, 0.0)
            combined[intent_id] = round(0.6 * r + 0.4 * s if r else 0.85 * s, 4)
        # A citizen describing a problem + asking status is a status query, not a new complaint.
        if "grievance_status" in rules and "grievance_register" in rules:
            combined["grievance_status"] += 0.1

        best = max(combined, key=combined.get)
        result = IntentResult(best, combined[best], "hybrid", dict(sorted(
            combined.items(), key=lambda kv: kv[1], reverse=True)[:4]))

        if result.confidence < self.min_confidence and self.gateway is not None and self.gateway.enabled:
            llm = await self._llm_classify(text, history)
            if llm and llm.confidence >= result.confidence:
                return llm
        if result.confidence < 0.3:
            return IntentResult("out_of_scope", result.confidence, result.method, result.candidates)
        return result

    async def _llm_classify(self, text: str, history: str) -> IntentResult | None:
        catalogue = "\n".join(f"- {i.id}: {i.description}" for i in self.intents.values())
        try:
            resp = await self.gateway.run_prompt("intent_classification", intents=catalogue,
                                                 message=text, history=history or "-")
            data = resp.json()
            intent = data.get("intent")
            if intent in self.intents:
                return IntentResult(intent, float(data.get("confidence", 0.7)), "llm")
        except Exception:  # LLM is an enhancement, never a single point of failure
            log.warning("LLM intent classification failed; using hybrid result", exc_info=True)
        return None
