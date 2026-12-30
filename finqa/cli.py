from __future__ import annotations

import argparse
import textwrap

from .evaluate import run
from .index import Index, load_segments
from .qa import answer


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="finqa", description="Ask questions of HDFC Bank's FY24 and FY25 annual reports.")
    p.add_argument("--embedder", help="sentence-transformers model for the dense index (default: offline LSA)")
    p.add_argument("--reranker", help="cross-encoder model used to reorder the top 40 passages")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--llm", action="store_true", help="write the answer with an OpenAI-compatible model")
    sub.add_parser("eval", help="run the benchmark")
    args = p.parse_args(argv)

    index = Index(load_segments(), embedder=args.embedder, reranker=args.reranker)
    if args.cmd == "ask":
        a = answer(index, args.question, use_llm=args.llm)
        print(textwrap.fill(a.text, 100))
        if a.answered:
            for h in a.evidence[:3]:
                print(f"\n[{h.segment.id}] FY20{h.segment.year - 1}-{h.segment.year}\n" + textwrap.shorten(h.segment.text, 240))
        return 0
    r = run(index)
    print(f"{'':16}hit@1  hit@5  MRR")
    for name, m in r["retrieval"].items():
        print(f"{name:16}{m['hit@1']:.2f}   {m['hit@5']:.2f}   {m['mrr']:.2f}")
    print("\nCorrect figure quoted: {} of {}".format(*r["answers"]))
    print("Unanswerable questions declined: {} of {}".format(*r["declined"]))
    for q, a in r["wrong"]:
        print(f"\nmissed: {q}\n  {a}")
    return 0
