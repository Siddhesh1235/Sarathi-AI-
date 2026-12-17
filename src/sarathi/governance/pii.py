"""PII detection & redaction (DPDP Act 2023 compliance, RFP 5.4.15).

Personal data is redacted *before* it is sent to any external LLM and before it is
written to logs/audit tables. Aadhaar numbers are masked to the last four digits as
required by UIDAI guidelines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Verhoeff checksum tables - used to avoid false positives on 12 digit Aadhaar numbers.
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_valid(number: str) -> bool:
    check = 0
    for i, digit in enumerate(reversed(number)):
        check = _D[check][_P[i % 8][int(digit)]]
    return check == 0


def luhn_valid(number: str) -> bool:
    digits = [int(d) for d in number]
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("AADHAAR", re.compile(r"(?<!\d)([2-9]\d{3})[\s-]?(\d{4})[\s-]?(\d{4})(?!\d)")),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")),
    ("PAN", re.compile(r"\b[A-Z]{3}[ABCFGHLJPTK][A-Z]\d{4}[A-Z]\b")),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+?91[\s-]?|0)?([6-9]\d{4})[\s-]?(\d{5})(?!\d)")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("VOTER_ID", re.compile(r"\b[A-Z]{3}\d{7}\b")),
]


@dataclass
class RedactionResult:
    text: str
    found: dict[str, int] = field(default_factory=dict)

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def redact_pii(text: str) -> RedactionResult:
    if not text:
        return RedactionResult(text=text or "")
    found: dict[str, int] = {}

    def bump(kind: str) -> None:
        found[kind] = found.get(kind, 0) + 1

    def sub_aadhaar(m: re.Match[str]) -> str:
        digits = "".join(m.groups())
        if not verhoeff_valid(digits):
            return m.group(0)
        bump("AADHAAR")
        return f"[AADHAAR-XXXX-XXXX-{digits[-4:]}]"

    def sub_card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if not (13 <= len(digits) <= 19 and luhn_valid(digits)):
            return m.group(0)
        bump("CARD")
        return f"[CARD-****{digits[-4:]}]"

    def sub_phone(m: re.Match[str]) -> str:
        bump("PHONE")
        return f"[PHONE-******{m.group(2)[-4:]}]"

    def sub_generic(kind: str) -> callable:
        def inner(_: re.Match[str]) -> str:
            bump(kind)
            return f"[{kind}]"

        return inner

    for kind, pattern in _PATTERNS:
        if kind == "AADHAAR":
            text = pattern.sub(sub_aadhaar, text)
        elif kind == "CARD":
            text = pattern.sub(sub_card, text)
        elif kind == "PHONE":
            text = pattern.sub(sub_phone, text)
        else:
            text = pattern.sub(sub_generic(kind), text)
    return RedactionResult(text=text, found=found)
