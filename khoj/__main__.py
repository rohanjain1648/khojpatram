"""Use KhojPatram on your own documents.

    python -m khoj ingest report.pdf notice.pdf scan.png      Patram 1.5 reads every page once (needs the GPU server or a 20 GB+ GPU)
    python -m khoj ask "How much was the dividend in 2002?"   cited answer, or 'Not found'
    python -m khoj search "2002 में लाभांश"                     pages only, no GPU needed
"""
import argparse
import json
import os

from .answer import NOT_FOUND, answer_job, parse, verify_job
from .corpus import DATA, all_pages, render
from .index import Embedder, Index
from .patram import READ, Patram

STORE = os.path.join(DATA, "library.jsonl")


def library():
    if not os.path.exists(STORE):
        raise SystemExit("Nothing ingested yet. Run: python -m khoj ingest file.pdf")
    with open(STORE, encoding="utf8") as f:
        return [json.loads(x) for x in f]


def ingest(paths):
    paths = [os.path.abspath(p) for p in paths]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f"File not found: {p}")
    keep = [r for r in library() if r["doc"] not in paths] if os.path.exists(STORE) else []
    pages = all_pages(paths)
    model = Patram()
    texts = model.generate([{"prompt": READ["patram_md"], "images": [render(d, n)], "max_tokens": 4096} for d, n in pages])
    rows = keep + [{"doc": d, "page": n, "text": t} for (d, n), t in zip(pages, texts)]
    os.makedirs(DATA, exist_ok=True)
    with open(STORE, "w", encoding="utf8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    cut = sum(model.truncated)
    print(f"{len(pages)} pages read from {len(paths)} file(s); library now has {len(rows)} pages." + (f" Warning: {cut} page(s) hit the length limit and may be incomplete." if cut else ""))


def show(hits):
    for h in hits:
        print(f"  {os.path.basename(h['doc'])}, page {h['page']}: {' '.join(h['text'].split())[:140]}")


def ask(question, k):
    hits = Index(library(), "block", Embedder()).search(question, "hybrid", k)
    model = Patram()
    raw = model.generate([answer_job(question, hits)], log=False)[0]
    answer, cite = parse(raw, hits)
    if answer != NOT_FOUND and "UNSUPPORTED" in model.generate([verify_job(question, answer, hits)], log=False)[0].upper():
        print(f"Not found. (Patram first read '{answer}', but the evidence check did not support it.)")
    elif answer == NOT_FOUND:
        print("Not found.")
    else:
        print(f"{answer}\n  Source: {os.path.basename(cite['doc'])}, page {cite['page']}" if cite else f"{answer}\n  Source: no page was cited; check the pages below.")
    print("Pages searched first:"); show(hits)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="khoj", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ingest", "ask", "search"]); ap.add_argument("args", nargs="+"); ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args()
    if a.command == "ingest":
        ingest(a.args)
    elif a.command == "ask":
        ask(" ".join(a.args), a.k)
    else:
        show(Index(library(), "block", Embedder()).search(" ".join(a.args), "hybrid", a.k))
