"""Structure-aware chunking: respects headings/paragraphs, adds overlap, keeps metadata."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from sarathi.nlp.text import split_sentences


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    position: int
    meta: dict = field(default_factory=dict)


_HEADING = re.compile(r"^(#{1,6}\s+.+|[A-Z][A-Za-z /&()-]{2,60}:)$")


def chunk_document(doc_id: str, title: str, content: str, meta: dict | None = None,
                   max_chars: int = 900, overlap_sentences: int = 1) -> list[Chunk]:
    meta = dict(meta or {})
    blocks: list[tuple[str, str]] = []  # (section heading, paragraph)
    section = title
    for para in re.split(r"\n\s*\n", content.strip()):
        para = para.strip()
        if not para:
            continue
        first_line = para.splitlines()[0].strip()
        if _HEADING.match(first_line):
            section = first_line.lstrip("# ").rstrip(":")
            para = "\n".join(para.splitlines()[1:]).strip()
            if not para:
                continue
        blocks.append((section, para))

    chunks: list[Chunk] = []
    buffer: list[str] = []
    current_section = title

    def flush() -> None:
        if not buffer:
            return
        body = " ".join(buffer).strip()
        # Title + section prefix gives every chunk standalone context for retrieval.
        text = f"{title} - {current_section}\n{body}" if current_section != title else f"{title}\n{body}"
        cid = hashlib.sha256(f"{doc_id}:{len(chunks)}:{body[:64]}".encode()).hexdigest()[:20]
        chunks.append(Chunk(cid, doc_id, text, len(chunks), {**meta, "section": current_section}))

    for section, para in blocks:
        if section != current_section and buffer:
            flush()
            buffer = []
        current_section = section
        for sentence in split_sentences(para) or [para]:
            if sum(len(s) for s in buffer) + len(sentence) > max_chars and buffer:
                flush()
                buffer = buffer[-overlap_sentences:] if overlap_sentences else []
            buffer.append(sentence)
    flush()
    return chunks
