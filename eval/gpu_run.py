"""Everything that needs the GPU, most important first. Each stage is saved as soon as it finishes.

    PATRAM_URL=http://localhost:8000/v1 python eval/gpu_run.py [core|more|formats]     (without PATRAM_URL the weights load in-process)

core    = Markdown reading, both baselines, English answers and the evidence check
more    = Hindi questions, evidence check on text answers, and the gold-page upper bound
formats = HTML, JSON and cropped readings, used for the retrieval comparison only
"""
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from khoj.answer import NOT_FOUND, answer_job, parse, verify_job  # noqa: E402
from khoj.corpus import DOCS, all_pages, pdf_path, questions, render  # noqa: E402
from khoj.index import Embedder, Index  # noqa: E402
from khoj.patram import READ, Patram  # noqa: E402

RES, K = os.path.join(ROOT, "results"), 3   # K and the retrieval settings were fixed before any Patram result was seen
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:4.0f}s]", *a, flush=True)


def save(name, rows):
    os.makedirs(os.path.dirname(os.path.join(RES, name)), exist_ok=True)
    with open(os.path.join(RES, name), "w", encoding="utf8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    say("saved", name, len(rows))


def cpu_readers(pages, images):
    import pymupdf
    rows = []
    for d in DOCS:
        with pymupdf.open(pdf_path(d)) as pdf:
            rows += [{"doc": d, "page": i + 1, "text": p.get_text()} for i, p in enumerate(pdf)]
    save("readings/pdf_text.jsonl", rows)
    from concurrent.futures import ThreadPoolExecutor

    import pytesseract
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as ex:
        texts = list(ex.map(lambda k: pytesseract.image_to_string(images[k]), pages))
    save("readings/tesseract.jsonl", [{"doc": d, "page": n, "text": t} for (d, n), t in zip(pages, texts)])


def load(name):
    with open(os.path.join(RES, "readings", name + ".jsonl"), encoding="utf8") as f:
        return [json.loads(x) for x in f]


def read(p, kind, pages, images):
    t = time.time()
    out = p.generate([{"prompt": READ[kind], "images": [images[k]], "max_tokens": 4096} for k in pages])
    dt = time.time() - t
    save(f"readings/{kind}.jsonl", [{"doc": d, "page": n, "text": x, "truncated": c} for (d, n), x, c in zip(pages, out, p.truncated)])
    say(kind, f"{dt / len(pages):.2f} s/page batched,", sum(p.truncated), "pages hit the length limit")
    return dt


def ask(p, name, qs, field, readings, look, hits=None):
    if hits is None:
        ix = Index(readings, "block", EMB)
        hits = [ix.search(q[field], "hybrid", K) for q in qs]
    texts = None if look else {(r["doc"], r["page"]): r["text"] for r in readings}
    raw = p.generate([answer_job(q[field], h, texts) for q, h in zip(qs, hits)])
    rows = []
    for q, h, r in zip(qs, hits, raw):
        a, c = parse(r, h)
        rows.append({"qid": q["qid"], "hits": [{"doc": x["doc"], "page": x["page"]} for x in h], "raw": r, "answer": a, "cite": c})
    save(f"answers/{name}.jsonl", rows)
    return rows


def verify(p, name, qs, field, rows):
    todo = [(q, r) for q, r in zip(qs, rows) if r["answer"] != NOT_FOUND]
    raw = p.generate([verify_job(q[field], r["answer"], r["hits"]) for q, r in todo])
    verdict = {q["qid"]: x for (q, _), x in zip(todo, raw)}
    out = []
    for r in rows:
        v = verdict.get(r["qid"])
        bad = v is not None and "UNSUPPORTED" in v.upper()
        out.append({**r, "verdict": v, "answer_before": r["answer"], "answer": NOT_FOUND if bad else r["answer"], "cite": None if bad else r["cite"]})
    save(f"answers/{name}.jsonl", out)


def record(secs, pages, p, *flags):
    """Keep the hardware and timing of every stage next to the results."""
    import subprocess
    path = os.path.join(RES, "run.json")
    old = {}
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            old = json.load(f)
    gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    with open(path, "w", encoding="utf8") as f:
        json.dump({"gpu": gpu, "seconds": {**old.get("seconds", {}), **secs}, "pages": len(pages), "date": time.strftime("%Y-%m-%d"), "backend": "vllm" if p.url else "transformers"}, f, indent=1)
    say("stage finished, scoring")
    subprocess.run([sys.executable, os.path.join(ROOT, "eval", "run_eval.py"), *flags])


def setup():
    global EMB
    EMB = Embedder()
    qs = questions()
    with open(os.path.join(ROOT, "eval", "questions_hi.json"), encoding="utf8") as f:
        hi = json.load(f)
    seen = {d: 0 for d in DOCS}
    for q in qs:
        q["hi"] = hi[q["doc"]][seen[q["doc"]]]; seen[q["doc"]] += 1
    return qs, all_pages()


def core():
    qs, pages = setup()
    images = {k: render(*k) for k in pages}
    say(len(pages), "pages,", len(qs), "questions")
    cpu = threading.Thread(target=cpu_readers, args=(pages, images)); cpu.start()
    p = Patram()
    secs = {"patram_md": read(p, "patram_md", pages, images)}
    md = load("patram_md")
    ask(p, "patram_text_en", qs, "question", md, look=False)
    verify(p, "patram_look_verify_en", qs, "question", ask(p, "patram_look_en", qs, "question", md, look=True))
    cpu.join()
    ask(p, "pdf_text_en", qs, "question", load("pdf_text"), look=False)
    ask(p, "tesseract_text_en", qs, "question", load("tesseract"), look=False)
    record(secs, pages, p, "--quick")


def more():
    qs, pages = setup()
    p, md = Patram(), load("patram_md")
    verify(p, "patram_look_verify_hi", qs, "hi", ask(p, "patram_look_hi", qs, "hi", md, look=True))
    ask(p, "pdf_text_hi", qs, "hi", load("pdf_text"), look=False)
    with open(os.path.join(RES, "answers", "patram_text_en.jsonl"), encoding="utf8") as f:
        verify(p, "patram_text_verify_en", qs, "question", [json.loads(x) for x in f])
    gold = [q for q in qs if q["pages"] and q["answer"] != "Not answerable"]
    ask(p, "oracle_look_en", gold, "question", md, look=True, hits=[[{"doc": q["doc"], "page": n} for n in q["pages"][:5]] for q in gold])
    record({}, pages, p, "--quick")


def formats():
    pages = all_pages()
    images = {k: render(*k) for k in pages}
    p, secs = Patram(), {}
    for kind in ("patram_html", "patram_json"):
        secs[kind] = read(p, kind, pages, images)
    halves, keys = {}, []
    for k in pages:
        w, h = images[k].size
        halves[(*k, 0)], halves[(*k, 1)] = images[k].crop((0, 0, w, int(h * .55))), images[k].crop((0, int(h * .45), w, h))
        keys += [(*k, 0), (*k, 1)]
    t = time.time()
    out = p.generate([{"prompt": READ["patram_md"], "images": [halves[k]], "max_tokens": 4096} for k in keys])
    secs["patram_md_crop"] = time.time() - t
    save("readings/patram_md_crop.jsonl", [{"doc": d, "page": n, "text": out[2 * i] + "\n\n" + out[2 * i + 1], "truncated": p.truncated[2 * i] or p.truncated[2 * i + 1]} for i, (d, n) in enumerate(pages)])
    record(secs, pages, p)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("core", "all"):
        core()
    if which in ("more", "all"):
        more()
    if which in ("formats", "all"):
        formats()
