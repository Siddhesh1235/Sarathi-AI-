"""Bulk-ingest department content (FAQs, circulars, policies) into the Knowledge Base.

Supported inputs: ``.md`` / ``.txt`` (one document per file; first line = title),
``.yaml`` (list of documents in the seed format), ``.pdf`` (text extracted with pypdf).
All ingested documents land as **draft** and must be approved in the admin portal before
citizens see them in production.

Usage:
    python scripts/ingest_kb.py <folder> --doc-type circular --department "Water Supply" [--language mr]
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sarathi.container import Container  # noqa: E402
from sarathi.nlp.language import detect_language  # noqa: E402


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "doc"


def read_documents(folder: Path, doc_type: str, department: str | None, language: str | None) -> list[dict]:
    docs: list[dict] = []
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            for d in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
                docs.append({**d, "doc_type": d.get("doc_type", doc_type),
                             "department": d.get("department", department)})
            continue
        if suffix in (".md", ".txt"):
            text = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                print(f"skip {path.name}: install pypdf for PDF ingestion")
                continue
            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        else:
            continue
        text = text.strip()
        if len(text) < 20:
            print(f"skip {path.name}: too short")
            continue
        title, _, body = text.partition("\n")
        title = title.lstrip("# ").strip() or path.stem
        docs.append({"id": f"{doc_type}-{slug(path.stem)}", "title": title[:250], "doc_type": doc_type,
                     "department": department, "content": body.strip() or text,
                     "language": language or detect_language(text).language,
                     "url": None, "keywords": []})
    return docs


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--doc-type", default="faq",
                        choices=["faq", "service", "policy", "circular", "help", "scheme", "facility", "office"])
    parser.add_argument("--department")
    parser.add_argument("--language", choices=["mr", "en", "hi"])
    parser.add_argument("--editor", default="bulk-ingest")
    args = parser.parse_args()

    c = Container()
    await c.startup()
    docs = read_documents(args.folder, args.doc_type, args.department, args.language)
    for d in docs:
        saved = await c.kb.upsert_document(d, editor=args.editor)
        print(f"  {saved['status']:<8} v{saved['version']}  {saved['id']}  {saved['title']}")
    print(f"Ingested {len(docs)} document(s) as DRAFT - approve them in the admin portal.")


if __name__ == "__main__":
    asyncio.run(main())
