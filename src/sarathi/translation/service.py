"""Real-time translation (RFP 5.4.9 C).

* System messages come from the human-reviewed catalogue ``config/i18n/messages.yaml``
  (never machine-translated at runtime - accuracy for official communication).
* Dynamic content (KB answers, broadcasts, survey questions) is translated via the LLM
  ``translate`` prompt, preserving IDs/numbers. Results are cached.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache

import yaml

from sarathi.core.config import CONFIG_DIR
from sarathi.core.logging import get_logger
from sarathi.nlp.language import detect_language

log = get_logger(__name__)
LANGUAGE_NAMES = {"mr": "Marathi", "hi": "Hindi", "en": "English"}


class MessageCatalog:
    def __init__(self, path=None, default_language: str = "mr"):
        with open(path or CONFIG_DIR / "i18n" / "messages.yaml", encoding="utf-8") as fh:
            self.messages: dict[str, dict[str, str]] = yaml.safe_load(fh)
        self.default_language = default_language

    def get(self, key: str, language: str, **values: object) -> str:
        entry = self.messages.get(key)
        if entry is None:
            raise KeyError(f"missing i18n message '{key}'")
        template = entry.get(language) or entry.get("en") or next(iter(entry.values()))
        try:
            return template.format(**values)
        except (KeyError, IndexError):
            return template


@lru_cache
def get_catalog() -> MessageCatalog:
    return MessageCatalog()


class TranslationService:
    def __init__(self, gateway, cache_size: int = 2000):
        self.gateway = gateway
        self._cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self.cache_size = cache_size

    @property
    def available(self) -> bool:
        return bool(self.gateway and self.gateway.enabled)

    async def translate(self, text: str, target_language: str, source_language: str | None = None) -> str:
        if not text.strip():
            return text
        source_language = source_language or detect_language(text).language
        if source_language == target_language or not self.available:
            return text
        key = (target_language, text)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        try:
            resp = await self.gateway.run_prompt("translate", text=text,
                                                 target_language_name=LANGUAGE_NAMES.get(target_language, "English"))
            translated = resp.text.strip() or text
        except Exception:
            log.warning("translation failed; returning source text", exc_info=True)
            return text
        self._cache[key] = translated
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return translated
