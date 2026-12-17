"""Multilingual sentiment analysis (RFP 5.4.2 B, 5.4.7 C).

Lexicon scorer with negation handling for English / Marathi / Hindi (native + romanised),
optionally refined by the ``sentiment_analysis`` prompt. Used for: escalation triggers,
grievance prioritisation, survey analytics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sarathi.nlp.text import tokenize

_POSITIVE = {
    "good", "great", "excellent", "thanks", "thank", "helpful", "fast", "quick", "resolved", "happy", "satisfied",
    "nice", "best", "clean", "awesome", "appreciate", "solved",
    "चांगले", "चांगली", "छान", "उत्तम", "धन्यवाद", "समाधानी", "आभार", "सुंदर", "जलद", "स्वच्छ",
    "changla", "chhan", "chan", "uttam", "dhanyawad", "samadhani", "bhari", "mast",
    "अच्छा", "अच्छी", "बढ़िया", "शुक्रिया", "संतुष्ट", "accha", "badhiya", "shukriya",
}
_NEGATIVE = {
    "bad", "worst", "poor", "slow", "pathetic", "useless", "angry", "dirty", "broken", "delay", "delayed",
    "never", "terrible", "horrible", "corrupt", "bribe", "ignored", "unresolved", "disgusting", "frustrated",
    "smell", "stinking", "danger", "dangerous", "sick", "fed",
    "वाईट", "खराब", "घाण", "उशीर", "त्रास", "भ्रष्ट", "लाच", "दुर्गंधी", "धोकादायक", "नाराज", "संताप", "बेकार",
    "vait", "kharab", "ghan", "ushir", "tras", "bekar", "faltu", "nalayak",
    "बुरा", "गंदा", "परेशान", "देरी", "रिश्वत", "bura", "ganda", "pareshan",
}
_NEGATORS = {"not", "no", "never", "नाही", "नको", "नहीं", "nahi", "nahin", "na", "न"}
_INTENSIFIERS = {"very", "too", "extremely", "खूप", "फार", "बहुत", "khup", "far", "bahut", "really"}


@dataclass(frozen=True)
class Sentiment:
    label: str  # positive | neutral | negative
    score: float  # -1..1
    urgency: str = "low"


_CLAUSE = re.compile(r"[,.;:!?।॥\n]+|\bbut\b|\bपण\b|\bलेकिन\b", re.IGNORECASE)
_EN_NEGATORS = {"not", "no", "never"}


def _clause_score(tokens: list[str]) -> float:
    score = 0.0
    for i, tok in enumerate(tokens):
        polarity = 1.0 if tok in _POSITIVE else -1.0 if tok in _NEGATIVE else 0.0
        if not polarity:
            continue
        # English negates before the word ("not good"); Marathi/Hindi after ("चांगले नाही").
        before, after = tokens[max(0, i - 2) : i], tokens[i + 1 : i + 3]
        if any(w in _EN_NEGATORS for w in before) or any(w in _NEGATORS for w in after):
            polarity *= -1
        if i > 0 and tokens[i - 1] in _INTENSIFIERS:
            polarity *= 1.5
        score += polarity
    return score


def analyze_sentiment(text: str) -> Sentiment:
    if not tokenize(text):
        return Sentiment("neutral", 0.0)
    score = sum(_clause_score(tokenize(clause)) for clause in _CLAUSE.split(text or "") if clause)
    exclaim = text.count("!")
    if score < 0 and exclaim:
        score -= 0.3 * min(exclaim, 3)
    normalised = max(-1.0, min(1.0, score / 3.0))
    label = "positive" if normalised > 0.15 else "negative" if normalised < -0.15 else "neutral"
    urgency = "high" if normalised <= -0.6 else "medium" if normalised < -0.15 else "low"
    return Sentiment(label, round(normalised, 3), urgency)
