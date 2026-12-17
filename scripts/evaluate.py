"""AI quality evaluation harness (RFP 5.3 - continuous optimisation of AI responses).

Measures, against golden datasets in ``evaluation/datasets``:
* intent accuracy (overall + per intent) and the confusion pairs to fix
* retrieval hit@1 / hit@3 for answerable questions
* no-answer precision (unanswerable questions correctly refused - hallucination guard)

Writes a timestamped JSON report to ``var/eval`` and exits non-zero when below the quality
gates, so it can block a CI/CD release after any change to prompts, KB or models.

Usage:  python scripts/evaluate.py [--min-intent 0.85] [--min-hit3 0.85] [--min-refusal 1.0]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sarathi.container import Container  # noqa: E402
from sarathi.nlp.entities import extract_entities  # noqa: E402


def load(name: str) -> list[dict]:
    path = ROOT / "evaluation" / "datasets" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def evaluate(args) -> int:
    c = Container()
    await c.startup()

    # ---------------------------------------------------------------- intents
    per_intent: dict[str, list[bool]] = defaultdict(list)
    confusions: Counter = Counter()
    for row in load("intents.jsonl"):
        result = await c.intents.classify(row["text"], extract_entities(row["text"]))
        ok = result.intent == row["intent"]
        per_intent[row["intent"]].append(ok)
        if not ok:
            confusions[(row["intent"], result.intent, row["text"])] += 1
    total = sum(len(v) for v in per_intent.values())
    intent_acc = sum(sum(v) for v in per_intent.values()) / total

    # -------------------------------------------------------------------- RAG
    hit1 = hit3 = answerable = refused_ok = unanswerable = 0
    rag_failures = []
    for row in load("rag.jsonl"):
        passages = await c.rag.retrieve(row["question"])
        docs = [p.doc_id.removesuffix("-mr") for p in passages]
        if row["expected_doc"] is None:
            unanswerable += 1
            refused_ok += int(not passages)
            if passages:
                rag_failures.append({"q": row["question"], "expected": None, "got": docs[:3]})
            continue
        answerable += 1
        hit1 += int(bool(docs) and docs[0] == row["expected_doc"])
        hit3 += int(row["expected_doc"] in docs[:3])
        if row["expected_doc"] not in docs[:3]:
            rag_failures.append({"q": row["question"], "expected": row["expected_doc"], "got": docs[:3]})

    report = {
        "at": datetime.now(timezone.utc).isoformat(),
        "llm_enabled": c.gateway.enabled, "providers": [p.name for p in c.gateway.providers],
        "embedder": c.embedder.id, "rag_min_relevance": c.rag.min_relevance,
        "intent": {"accuracy": round(intent_acc, 3), "n": total,
                   "per_intent": {k: round(sum(v) / len(v), 2) for k, v in sorted(per_intent.items())},
                   "errors": [{"expected": e, "got": g, "text": t} for (e, g, t) in confusions]},
        "rag": {"hit@1": round(hit1 / answerable, 3), "hit@3": round(hit3 / answerable, 3),
                "no_answer_precision": round(refused_ok / unanswerable, 3) if unanswerable else None,
                "failures": rag_failures},
    }
    out_dir = c.settings.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"eval-{datetime.now():%Y%m%d-%H%M%S}.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in report.items() if k not in ("intent", "rag")}, ensure_ascii=False))
    print(f"Intent accuracy   : {report['intent']['accuracy']:.1%}  (n={total})")
    print(f"Retrieval hit@1   : {report['rag']['hit@1']:.1%}")
    print(f"Retrieval hit@3   : {report['rag']['hit@3']:.1%}")
    print(f"No-answer precision: {report['rag']['no_answer_precision']:.1%}")
    for err in report["intent"]["errors"]:
        print(f"  intent miss: {err['text']!r} expected={err['expected']} got={err['got']}")
    for fail in rag_failures:
        print(f"  rag miss: {fail}")
    print(f"Report: {out_file}")

    gates = [intent_acc >= args.min_intent, hit3 / answerable >= args.min_hit3,
             (refused_ok / unanswerable if unanswerable else 1) >= args.min_refusal]
    print("QUALITY GATES:", "PASS" if all(gates) else "FAIL")
    return 0 if all(gates) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-intent", type=float, default=0.85)
    parser.add_argument("--min-hit3", type=float, default=0.85)
    parser.add_argument("--min-refusal", type=float, default=1.0)
    sys.exit(asyncio.run(evaluate(parser.parse_args())))


if __name__ == "__main__":
    main()
