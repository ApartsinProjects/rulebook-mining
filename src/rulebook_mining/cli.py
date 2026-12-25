"""Command line: rulebook-mining build|classify|show. Data files are JSONL with "text" (and "label")."""
import argparse, json, sys
from . import build, Rulebook, evaluate


def _read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(prog="rulebook-mining")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("build", help="write a rulebook from labelled JSONL")
    m.add_argument("data"); m.add_argument("-o", "--out", required=True)
    m.add_argument("--item", default="item"); m.add_argument("--label", default="category")
    m.add_argument("--budget", type=int, default=2000); m.add_argument("--words", type=int, default=110)
    m.add_argument("--excerpt", type=int, default=500); m.add_argument("--spend-cap", type=float)
    m.add_argument("--writer", default="gpt-4.1"); m.add_argument("--classifier", default="gpt-4o-mini")
    c = sub.add_parser("classify", help="classify JSONL texts; prints accuracy if labels are present")
    c.add_argument("rulebook"); c.add_argument("data"); c.add_argument("-o", "--out"); c.add_argument("--model")
    s = sub.add_parser("show", help="print the rulebook as text"); s.add_argument("rulebook")
    s.add_argument("--prompt", action="store_true", help="print the full classifier prompt")
    a = p.parse_args(argv)
    if a.cmd == "build":
        rb = build(_read(a.data), a.item, a.label, budget=a.budget, words=a.words, excerpt=a.excerpt, writer=a.writer,
                   classifier=a.classifier, spend_cap=a.spend_cap)
        rb.save(a.out); print(f"wrote {a.out} ({len(rb.text())} characters)")
    elif a.cmd == "classify":
        rb = Rulebook.load(a.rulebook); rows = _read(a.data); preds = rb.classify([r["text"] for r in rows], model=a.model)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                for r, y in zip(rows, preds): f.write(json.dumps({**r, "pred": y}, ensure_ascii=False) + "\n")
        if all("label" in r for r in rows): print(json.dumps(evaluate(preds, [r["label"] for r in rows])))
    else:
        rb = Rulebook.load(a.rulebook); print(rb.prompt() if a.prompt else rb.text())


if __name__ == "__main__":
    sys.exit(main())
