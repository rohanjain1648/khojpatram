"""Build docs/data/*.json for the static demo from the recorded Patram outputs.  python eval/export_site.py CONFIG_EN CONFIG_HI"""
import base64
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "eval")]
from khoj.corpus import DOCS, pdf_url, questions  # noqa: E402
from khoj.index import EMBED_MODEL, Embedder, Index  # noqa: E402
from metrics import score  # noqa: E402

rows = lambda p: [json.loads(x) for x in open(os.path.join(ROOT, "results", p), encoding="utf8")]
rd = rows("readings/patram_md.jsonl")
ix = Index(rd, "block", Embedder())
chunks = [{"id": i, **c, "vec": base64.b64encode(np.round(v * 127).astype(np.int8).tobytes()).decode()} for i, (c, v) in enumerate(zip(ix.chunks, ix.vec))]
docs = {d: {"title": t, "pdf_url": pdf_url(d), "pages": sum(r["doc"] == d for r in rd)} for d, t in DOCS.items()}
hi = json.load(open(os.path.join(ROOT, "eval", "questions_hi.json"), encoding="utf8")); n = dict.fromkeys(DOCS, 0)
qs = {}
for q in questions():
    q["hi"] = hi[q["doc"]][n[q["doc"]]]; n[q["doc"]] += 1; qs[q["qid"]] = q
out = []
for cfg, lang, field in ((sys.argv[1], "en", "question"), (sys.argv[2], "hi", "hi")):
    for r in rows(f"answers/{cfg}.jsonl"):
        q = qs[r["qid"]]
        out.append({"qid": r["qid"], "lang": lang, "question": q[field], "answer": r["answer"], "pages": [r["cite"]] if r["cite"] else [], "found": r["answer"] != "Not found", "gold": q["answer"], "correct": score(q["answer"], r["answer"], q["format"]) >= 0.5})
os.makedirs(os.path.join(ROOT, "docs", "data"), exist_ok=True)
for name, obj in (("index", {"docs": docs, "chunks": chunks, "embed_model": EMBED_MODEL, "reader": "Patram 1.5"}), ("answers", out)):
    with open(os.path.join(ROOT, "docs", "data", name + ".json"), "w", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
print(len(chunks), "chunks,", len(out), "answers,", sum(o["correct"] for o in out), "correct")
