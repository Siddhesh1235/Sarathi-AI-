"""Okapi BM25 keyword index - complements dense retrieval for IDs, ward names, exact terms."""

from __future__ import annotations

import math
from collections import Counter

from sarathi.nlp.text import content_tokens


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.doc_tf: list[Counter] = []
        self.doc_len: list[int] = []
        self.df: Counter = Counter()
        self.avgdl = 0.0

    def build(self, items: list[tuple[str, str]]) -> None:
        self.ids, self.doc_tf, self.doc_len, self.df = [], [], [], Counter()
        for item_id, text in items:
            toks = content_tokens(text)
            tf = Counter(toks)
            self.ids.append(item_id)
            self.doc_tf.append(tf)
            self.doc_len.append(len(toks))
            self.df.update(tf.keys())
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float, float]]:
        """Returns ``(id, bm25_score, coverage)``; coverage = share of distinct query terms matched.
        Coverage matters for gating: one shared common word ("year") is not relevance."""
        if not self.ids:
            return []
        n = len(self.ids)
        q = list(dict.fromkeys(content_tokens(query)))
        if not q:
            return []
        scores: list[tuple[str, float, float]] = []
        for idx, tf in enumerate(self.doc_tf):
            score, matched = 0.0, 0
            for term in q:
                if term not in tf:
                    continue
                matched += 1
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                denom = tf[term] + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / (self.avgdl or 1))
                score += idf * tf[term] * (self.k1 + 1) / denom
            if score > 0:
                scores.append((self.ids[idx], score, matched / len(q)))
        scores.sort(key=lambda kv: kv[1], reverse=True)
        return scores[:top_k]
