"""Language-agnostic text utilities (Devanagari aware)."""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?।॥])\s+|\n+")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")

STOPWORDS: set[str] = {
    # English
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "and", "or", "in", "on", "at",
    "for", "with", "by", "from", "it", "this", "that", "these", "those", "i", "me", "my", "we", "our", "you",
    "your", "he", "she", "they", "them", "his", "her", "their", "what", "which", "who", "how", "when",
    "where", "do", "does", "did", "can", "could", "will", "would", "should", "please", "pls", "about",
    "as", "if", "so", "not", "no", "yes", "have", "has", "had", "there", "here", "am", "any", "some",
    # Marathi
    "आहे", "आहेत", "होते", "होता", "आणि", "व", "किंवा", "हा", "ही", "हे", "तो", "ती", "ते", "मी", "माझा",
    "माझी", "माझे", "माझ्या", "तुम्ही", "तुमचा", "आम्ही", "काय", "कसे", "कसा", "कुठे", "केव्हा", "का",
    "ला", "ना", "चा", "ची", "चे", "च्या", "मध्ये", "वर", "साठी", "पण", "तर", "नाही", "करा", "कृपया", "मला",
    # Hindi
    "है", "हैं", "था", "थी", "और", "या", "यह", "वह", "मैं", "मेरा", "मेरी", "मेरे", "आप", "आपका", "हम",
    "क्या", "कैसे", "कहाँ", "कब", "को", "की", "के", "में", "पर", "से", "लिए", "भी", "नहीं", "मुझे",
    # Romanised Marathi / Hindi function words
    "ahe", "aahe", "ani", "kay", "kasa", "kase", "kuthe", "majha", "maza", "mazha", "mala", "tumhi", "la",
    "chi", "cha", "che", "madhe", "sathi", "pan", "nahi", "hai", "mera", "meri", "kya", "kaise", "kahan",
    "mujhe", "aap", "ka", "ki", "ke", "mein", "se", "liye", "bhi", "ho", "hota",
}


def normalize(text: str) -> str:
    """NFC normalise, collapse whitespace, strip zero-width chars, lowercase Latin."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("​", "").replace("‌", "").replace("‍", "")
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text or "") if s and s.strip()]


def char_ngrams(text: str, n_values: tuple[int, ...] = (2, 3, 4)) -> list[str]:
    """Character n-grams - robust to Marathi inflection and romanisation spelling variants."""
    grams: list[str] = []
    for token in tokenize(text):
        padded = f" {token} "
        for n in n_values:
            grams.extend(padded[i : i + n] for i in range(max(len(padded) - n + 1, 1)))
    return grams


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
