"""OCR, document reading, image understanding and verification support (RFP 5.4.10).

Pipeline: multimodal LLM extraction (schema-driven) -> PII masking -> validation ->
optional verification against application data. Tesseract OCR (if installed) is the
offline fallback for raw text; PDFs are read with ``pypdf`` when available.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import yaml

from sarathi.core.config import CONFIG_DIR
from sarathi.core.logging import get_logger
from sarathi.governance.pii import redact_pii
from sarathi.llm.base import ImagePart

log = get_logger(__name__)
SUPPORTED_IMAGES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024


@dataclass
class ExtractionResult:
    document_type: str
    fields: dict = field(default_factory=dict)
    full_text: str = ""
    legibility: str = "unknown"
    issues: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    method: str = "none"  # llm_vision | tesseract | pdf_text | none

    @property
    def usable(self) -> bool:
        return self.method != "none" and not self.missing_required


class DocumentAIService:
    def __init__(self, gateway, schema_path=None):
        self.gateway = gateway
        with open(schema_path or CONFIG_DIR / "taxonomy" / "document_types.yaml", encoding="utf-8") as fh:
            self.types: dict = yaml.safe_load(fh)["document_types"]

    # ----------------------------------------------------------- extraction
    async def extract(self, data: bytes, mime_type: str, document_type: str = "generic") -> ExtractionResult:
        schema = self.types.get(document_type, self.types["generic"])
        mime = mime_type.split(";")[0].lower()

        if mime == "application/pdf":
            text = self._pdf_text(data)
            return self._finalise(ExtractionResult(document_type, full_text=text,
                                                   method="pdf_text" if text else "none"), schema)

        if mime not in SUPPORTED_IMAGES or len(data) > MAX_IMAGE_BYTES:
            return ExtractionResult(document_type, issues=[f"unsupported file ({mime}, {len(data)} bytes)"])

        if self.gateway is not None and self.gateway.enabled:
            try:
                resp = await self.gateway.run_prompt(
                    "document_extraction", images=[ImagePart(data, mime)], document_type=schema["label"],
                    fields=", ".join(schema["fields"]), max_tokens=1200)
                payload = resp.json()
                result = ExtractionResult(
                    document_type=payload.get("document_type_detected") or document_type,
                    fields={k: payload.get("fields", {}).get(k) for k in schema["fields"]},
                    full_text=payload.get("full_text", ""), legibility=payload.get("legibility", "unknown"),
                    issues=list(payload.get("issues", [])), method="llm_vision")
                return self._finalise(result, schema)
            except Exception:
                log.warning("vision extraction failed; trying OCR fallback", exc_info=True)

        text = self._tesseract(data)
        return self._finalise(ExtractionResult(document_type, full_text=text,
                                               method="tesseract" if text else "none"), schema)

    def _finalise(self, result: ExtractionResult, schema: dict) -> ExtractionResult:
        # Mask PII: Aadhaar -> last 4 only, phone numbers, etc. (DPDP / UIDAI).
        result.full_text = redact_pii(result.full_text).text
        for key, value in list(result.fields.items()):
            if isinstance(value, str):
                masked = redact_pii(value).text
                if key == "aadhaar_last4":
                    digits = re.sub(r"\D", "", value)
                    masked = digits[-4:] if digits else None
                result.fields[key] = masked
        result.missing_required = [f for f in schema.get("required", []) if not result.fields.get(f)]
        return result

    @staticmethod
    def _tesseract(data: bytes) -> str:
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            return ""
        try:
            return pytesseract.image_to_string(Image.open(io.BytesIO(data)), lang="mar+hin+eng").strip()
        except Exception:
            log.warning("tesseract OCR failed", exc_info=True)
            return ""

    @staticmethod
    def _pdf_text(data: bytes) -> str:
        try:
            from pypdf import PdfReader
        except ImportError:
            return ""
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((page.extract_text() or "") for page in reader.pages[:10]).strip()
        except Exception:
            log.warning("PDF text extraction failed", exc_info=True)
            return ""

    # --------------------------------------------------------- verification
    @staticmethod
    def verify(extracted: dict, expected: dict, threshold: float = 0.85) -> dict:
        """Application document verification support: fuzzy-compare extracted fields with
        what the citizen declared. Output is advisory - final decision stays with the officer."""
        checks = {}
        for key, exp in expected.items():
            got = extracted.get(key)
            if got is None or exp is None:
                checks[key] = {"match": None, "score": 0.0, "note": "not available"}
                continue
            a, b = re.sub(r"\s+", " ", str(got).lower()).strip(), re.sub(r"\s+", " ", str(exp).lower()).strip()
            score = SequenceMatcher(None, a, b).ratio()
            checks[key] = {"match": score >= threshold, "score": round(score, 3)}
        decided = [c["match"] for c in checks.values() if c["match"] is not None]
        return {"checks": checks, "all_matched": bool(decided) and all(decided),
                "needs_manual_review": not decided or not all(decided)}

    # ---------------------------------------------------- complaint images
    async def analyze_complaint_image(self, data: bytes, mime_type: str, caption: str, categories: dict) -> dict | None:
        if not (self.gateway is not None and self.gateway.enabled) or mime_type.split(";")[0] not in SUPPORTED_IMAGES:
            return None
        catalogue = ", ".join(categories)
        try:
            resp = await self.gateway.run_prompt("grievance_image_analysis", images=[ImagePart(data, mime_type)],
                                                 categories=catalogue, caption=caption or "-")
            return resp.json()
        except Exception:
            log.warning("complaint image analysis failed", exc_info=True)
            return None
