"""One script, all results. Scores the recorded Patram 1.5 outputs in results/ (no GPU needed) and writes results/results.json.

    python eval/run_eval.py            score the recorded outputs
    python eval/run_eval.py --quick    main chunking only, a few seconds
    python eval/gpu_run.py             regenerate every output on a GPU first, then score
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "eval")]
from khoj.corpus import DOCS, pdf_path, questions  # noqa: E402
from khoj.index import Embedder, Index  # noqa: E402
from metrics import ci, mean, paired, score  # noqa: E402

RES = os.path.join(ROOT, "results")
READERS = ["pdf_text", "tesseract", "patram_md", "patram_html", "patram_json", "patram_md_crop"]
ANSWERS = ["pdf_text_en", "tesseract_text_en", "patram_text_en", "patram_text_verify_en", "patram_look_en", "patram_look_verify_en",
           "pdf_text_hi", "patram_look_hi", "patram_look_verify_hi", "oracle_look_en"]


def rows(path):
    path = os.path.join(RES, path)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8") as f:
        return [json.loads(x) for x in f]


def pct(x):
    return "   -  " if x is None else f"{100 * x:5.1f}%"


def baseline_reading():
    """The PDF text layer needs no GPU, so build it when results/ does not have it."""
    import pymupdf
    os.makedirs(os.path.join(RES, "readings"), exist_ok=True)
    with open(os.path.join(RES, "readings", "pdf_text.jsonl"), "w", encoding="utf8", newline="\n") as f:
        for d in DOCS:
            with pymupdf.open(pdf_path(d)) as pdf:
                f.writelines(json.dumps({"doc": d, "page": i + 1, "text": p.get_text()}, ensure_ascii=False) + "\n" for i, p in enumerate(pdf))


def main():
    if rows("readings/pdf_text.jsonl") is None:
        baseline_reading()
    qs = questions()
    with open(os.path.join(ROOT, "eval", "questions_hi.json"), encoding="utf8") as f:
        hi = json.load(f)
    n = {d: 0 for d in DOCS}
    for q in qs:
        q["hi"] = hi[q["doc"]][n[q["doc"]]]; n[q["doc"]] += 1
    byid = {q["qid"]: q for q in qs}
    ev = [q for q in qs if q["pages"] and q["answer"] != "Not answerable"]
    visual = [bool({"Table", "Chart", "Figure"} & set(q["sources"])) for q in ev]
    emb, retr, ranks = Embedder(), [], {}
    print(f"\nPAGE RETRIEVAL  {len(ev)} answerable questions over {sum(1 for _ in rows('readings/pdf_text.jsonl') or [])} pages from {len(DOCS)} documents")
    print("R@k = at least one evidence page in the top k\n")
    print(f"{'reader':16}{'chunks':8}{'search':8}{'lang':5}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'MRR':>7}   R@3 table/chart/figure | text only")
    for reader in READERS:
        r = rows(f"readings/{reader}.jsonl")
        if r is None:
            continue
        for how in (("block",) if "--quick" in sys.argv else ("page", "fixed", "block", "row")):
            if how == "row" and reader in ("pdf_text", "tesseract"):
                continue
            ix = Index(r, how, emb)
            for mode in ("bm25", "dense", "hybrid"):
                for lang, field in (("en", "question"), ("hi", "hi")):
                    rk = []
                    for q in ev:
                        got = [(h["doc"], h["page"]) for h in ix.search(q[field], mode, 72)]
                        rk.append(min([got.index((q["doc"], p)) + 1 for p in q["pages"] if (q["doc"], p) in got] or [999]))
                    ranks[(reader, how, mode, lang)] = rk
                    hit = [float(x <= 3) for x in rk]
                    row = {"reader": reader, "chunk": how, "retriever": mode, "lang": lang, "n": len(ev), "r1": mean([x <= 1 for x in rk]),
                           "r3": mean(hit), "r5": mean([x <= 5 for x in rk]), "mrr": mean([1 / x if x < 999 else 0 for x in rk]), "r3_ci": ci(hit),
                           "r3_visual": mean([h for h, v in zip(hit, visual) if v]), "r3_text": mean([h for h, v in zip(hit, visual) if not v])}
                    retr.append(row)
                    if mode == "hybrid" or (reader, how) == ("patram_md", "block"):
                        print(f"{reader:16}{how:8}{mode:8}{lang:5}" + "".join(f"{100 * row[k]:7.1f}" for k in ("r1", "r3", "r5", "mrr")) + f"   {pct(row['r3_visual'])} | {pct(row['r3_text'])}")
    qa, sc, detail = [], {}, []
    print("\nANSWERS  MMLongBench-Doc scoring rules, top 3 pages, no LLM judge\n")
    print(f"{'configuration':26}{'n':>4}{'score':>8}{'95% CI':>17}{'answerable':>12}{'unanswerable':>14}{'false not-found':>17}{'cited page right':>18}")
    for name in ANSWERS:
        a = rows(f"answers/{name}.jsonl")
        if a is None:
            continue
        s, yes, no, fa, cite = [], [], [], [], []
        for x in a:
            q = byid[x["qid"]]; una = q["answer"] == "Not answerable"
            v = score(q["answer"], x["answer"], q["format"]); s.append(v); (no if una else yes).append(v)
            if not una:
                fa.append(float(x["answer"] == "Not found"))
                if x["answer"] != "Not found" and q["pages"]:
                    cite.append(float(bool(x["cite"]) and x["cite"]["doc"] == q["doc"] and x["cite"]["page"] in q["pages"]))
            detail.append({"config": name, "qid": q["qid"], "question": q["question"], "gold": q["answer"], "gold_pages": q["pages"], "answer": x["answer"], "cite": x["cite"], "hits": x["hits"], "score": v})
        sc[name] = {x["qid"]: v for x, v in zip(a, s)}
        r = {"config": name, "lang": name[-2:], "n": len(s), "acc": mean(s), "acc_ci": ci(s), "answerable_acc": mean(yes), "unanswerable_acc": mean(no), "false_abstain": mean(fa), "cite_acc": mean(cite)}
        qa.append(r)
        print(f"{name:26}{len(s):4}{pct(r['acc']):>8}{'[' + pct(r['acc_ci'][0]).strip() + ', ' + pct(r['acc_ci'][1]).strip() + ']':>17}{pct(r['answerable_acc']):>12}{pct(r['unanswerable_acc']):>14}{pct(r['false_abstain']):>17}{pct(r['cite_acc']):>18}")
    comp = []
    for a, b in (("patram_text_en", "pdf_text_en"), ("patram_text_en", "tesseract_text_en"), ("patram_look_en", "patram_text_en"), ("patram_look_verify_en", "patram_look_en"),
                 ("patram_look_verify_en", "pdf_text_en"), ("patram_look_verify_hi", "pdf_text_hi"), ("patram_look_verify_hi", "patram_look_verify_en")):
        if a in sc and b in sc:
            comp.append({"a": a, "b": b, **paired([sc[a][k] for k in sc[a]], [sc[b][k] for k in sc[a]])})
    if comp:
        print("\nPAIRED DIFFERENCES  same questions, 95% bootstrap interval; an interval that crosses 0 is not a clear difference\n")
        for c in comp:
            print(f"{c['a']:24} - {c['b']:24}{100 * c['diff']:+6.1f} pts  [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}]  better on {c['better']}, worse on {c['worse']}")
    run = {}
    if os.path.exists(os.path.join(RES, "run.json")):
        with open(os.path.join(RES, "run.json"), encoding="utf8") as f:
            run = json.load(f)
    out = {"meta": {"model": "bharatgenai/Patram1.5-7B", "gpu": run.get("gpu"), "pages": run.get("pages"), "docs": len(DOCS), "questions": len(qs), "answerable": sum(q["answer"] != "Not answerable" for q in qs),
                    "unanswerable": sum(q["answer"] == "Not answerable" for q in qs), "date": run.get("date"), "benchmark": "MMLongBench-Doc, 4-document subset"}, "retrieval": retr, "qa": qa, "paired": comp,
           "speed": {"sec_per_page": run["seconds"]["patram_md"] / run["pages"]} if run else {}}
    with open(os.path.join(RES, "results.json"), "w", encoding="utf8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    with open(os.path.join(RES, "per_question.jsonl"), "w", encoding="utf8", newline="\n") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in detail)


if __name__ == "__main__":
    main()
