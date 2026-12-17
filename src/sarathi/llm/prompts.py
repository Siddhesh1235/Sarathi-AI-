"""Versioned prompt library (RFP 5.4.2 prompt orchestration; 5.4.8 prompt library ownership).

Prompts live as YAML under ``config/prompts`` - reviewed, versioned and owned by PCMC,
never hard-coded in application logic. Every LLM call is logged with prompt id+version.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

import yaml

from sarathi.core.config import CONFIG_DIR


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    version: str
    description: str
    owner: str
    system: str
    user: str
    json_output: bool = False
    temperature: float | None = None
    # Output-token cap for this prompt (token budget, RFP Annexure 13). None = global default.
    max_tokens: int | None = None

    def render(self, **variables: object) -> tuple[str, str]:
        values = {k: ("" if v is None else str(v)) for k, v in variables.items()}
        return Template(self.system).safe_substitute(values), Template(self.user).safe_substitute(values)


class PromptRegistry:
    def __init__(self, directory: Path | None = None):
        self.directory = directory or CONFIG_DIR / "prompts"
        self._prompts: dict[str, PromptTemplate] = {}
        self.reload()

    def reload(self) -> None:
        prompts: dict[str, PromptTemplate] = {}
        for path in sorted(self.directory.glob("*.yaml")):
            with open(path, encoding="utf-8") as fh:
                doc = yaml.safe_load(fh)
            items = doc if isinstance(doc, list) else [doc]
            for item in items:
                tpl = PromptTemplate(
                    id=item["id"], version=str(item.get("version", "1")),
                    description=item.get("description", ""), owner=item.get("owner", "PCMC"),
                    system=item.get("system", ""), user=item.get("user", "$input"),
                    json_output=bool(item.get("json_output", False)), temperature=item.get("temperature"),
                    max_tokens=int(item["max_tokens"]) if item.get("max_tokens") else None,
                )
                prompts[tpl.id] = tpl
        self._prompts = prompts

    def get(self, prompt_id: str) -> PromptTemplate:
        try:
            return self._prompts[prompt_id]
        except KeyError as exc:
            raise KeyError(f"Unknown prompt '{prompt_id}'. Available: {sorted(self._prompts)}") from exc

    def list(self) -> list[dict]:
        return [{"id": p.id, "version": p.version, "description": p.description, "owner": p.owner,
                 "json_output": p.json_output, "max_tokens": p.max_tokens} for p in self._prompts.values()]


@lru_cache
def get_prompt_registry() -> PromptRegistry:
    return PromptRegistry()
