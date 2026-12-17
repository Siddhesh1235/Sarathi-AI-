"""Automatic language detection (RFP 5.4.9 C).

Detects Marathi, Hindi and English in both native script and romanised form
("majha complaint kuthe ahe" is Marathi). Distinguishing Marathi from Hindi in
Devanagari uses high-frequency function words plus the letter ळ, which is common in
Marathi and practically absent in Hindi.
"""

from __future__ import annotations

from dataclasses import dataclass

from sarathi.nlp.text import DEVANAGARI, tokenize

_MR_DEVA = {"आहे", "आहेत", "नाही", "माझा", "माझी", "माझे", "माझ्या", "करा", "पाहिजे", "कुठे", "झाला", "झाली",
            "तुम्ही", "मला", "काय", "आणि", "आम्ही", "होते", "केले", "मध्ये", "साठी", "कसे", "कधी", "येथे",
            "आमच्या", "तक्रार", "दाखला", "पाणी", "नको", "हवे", "द्या", "सांगा"}
_HI_DEVA = {"है", "हैं", "नहीं", "मेरा", "मेरी", "मेरे", "क्या", "कहाँ", "कहां", "चाहिए", "मुझे", "आप", "और",
            "हम", "था", "थी", "में", "कैसे", "कब", "यहाँ", "हमारे", "शिकायत", "प्रमाणपत्र", "बताइए", "दीजिए",
            "करना", "करें"}
_MR_ROMAN = {"ahe", "aahe", "ahet", "majha", "maza", "mazha", "majhi", "mazi", "majhe", "maze", "kara",
             "karaycha", "karayche", "pahije", "kuthe", "zala", "jhala", "zali", "tumhi", "mala",
             "aamhi", "amhi", "ani", "sagle", "sanga", "dya", "nako", "hava", "kadhi",
             "kasa", "kase", "kay", "madhe", "sathi", "aamchya", "amchya", "nahi", "kahihi", "banv", "kar"}
_HI_ROMAN = {"hai", "hain", "mera", "meri", "mere", "kya", "kahan", "kaha", "chahiye", "mujhe", "aap",
             "hum", "tha", "thi", "mein", "kaise", "kab", "yahan", "hamare", "bataiye", "dijiye", "karna",
             "karo", "kijiye", "nahin", "aur"}
_EN_COMMON = {"the", "is", "my", "where", "how", "what", "please", "complaint", "status", "certificate",
              "water", "tax", "bill", "property", "want", "need", "check", "register", "birth", "death",
              "hello", "hi", "thanks", "thank", "you", "i", "a", "to", "of", "for", "and", "in", "can"}


@dataclass(frozen=True)
class LanguageResult:
    language: str  # ISO 639-1: mr | hi | en
    script: str  # Deva | Latn
    confidence: float

    @property
    def romanized(self) -> bool:
        return self.script == "Latn" and self.language != "en"


def detect_language(text: str, default: str = "mr") -> LanguageResult:
    if not text or not text.strip():
        return LanguageResult(default, "Latn", 0.0)

    deva_chars = len(DEVANAGARI.findall(text))
    alpha_chars = sum(1 for c in text if c.isalpha()) or 1
    tokens = tokenize(text)

    if deva_chars / alpha_chars > 0.4:
        mr = sum(t in _MR_DEVA for t in tokens) + 2 * text.count("ळ")
        hi = sum(t in _HI_DEVA for t in tokens)
        if mr == hi:
            return LanguageResult(default if default in ("mr", "hi") else "mr", "Deva", 0.5)
        lang = "mr" if mr > hi else "hi"
        return LanguageResult(lang, "Deva", round(max(mr, hi) / (mr + hi), 2))

    mr = sum(t in _MR_ROMAN for t in tokens)
    hi = sum(t in _HI_ROMAN for t in tokens)
    en = sum(t in _EN_COMMON for t in tokens)
    # Romanised Indic usually still contains English nouns ("complaint"), so Indic
    # function words are weighted higher than English content words.
    scores = {"mr": mr * 1.5, "hi": hi * 1.5, "en": en * 1.0}
    lang = max(scores, key=scores.get)
    total = sum(scores.values())
    if total == 0:
        return LanguageResult("en", "Latn", 0.4)
    return LanguageResult(lang, "Latn", round(scores[lang] / total, 2))
