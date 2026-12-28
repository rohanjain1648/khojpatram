"""Benchmark corpus: four MMLongBench-Doc PDFs searched together as one collection."""
import ast
import functools
import os
import urllib.parse
import urllib.request

REPO = "yubo2333/MMLongBench-Doc"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DOCS = {
    "afe620b9beac86c1027b96d31d396407.pdf": "Godfrey Phillips India annual report 2002-03",
    "05-03-18-political-release.pdf": "Pew Research political release, May 2018",
    "e79deb02a0c0e87511080836c5d4347b.pdf": "Florida Department of Health strategic plan",
    "8dfc21ec151fb9d3578fc32d5c4e5df9.pdf": "College Board Search guide",
}


def _fetch(path, dest):
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        req = urllib.request.Request(BASE + urllib.parse.quote(path), headers={"User-Agent": "khojpatram"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        with open(dest, "wb") as f:
            f.write(data)
    return dest


def pdf_url(doc):
    return BASE + "documents/" + urllib.parse.quote(doc)


def pdf_path(doc):
    """Benchmark PDFs are downloaded on demand and never committed to this repository."""
    if os.path.exists(doc):
        return doc
    return _fetch("documents/" + doc, os.path.join(DATA, "pdfs", doc))


def questions():
    import pyarrow.parquet as pq
    path = _fetch("data/train-00000-of-00001.parquet", os.path.join(DATA, "questions.parquet"))
    out = []
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        if r["doc_id"] in DOCS:
            out.append({
                "qid": f"q{i:04d}", "doc": r["doc_id"], "question": " ".join(r["question"].split()),
                "answer": r["answer"], "format": r["answer_format"],
                "pages": ast.literal_eval(r["evidence_pages"]), "sources": ast.literal_eval(r["evidence_sources"]),
            })
    return out


@functools.lru_cache(maxsize=400)
def render(doc, page, max_side=1600):
    """Render one page (1-based) as a PIL image."""
    import pymupdf
    from PIL import Image
    with pymupdf.open(pdf_path(doc)) as pdf:
        p = pdf[page - 1]
        zoom = max_side / max(p.rect.width, p.rect.height)
        pix = p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def all_pages(docs=None):
    import pymupdf
    out = []
    for d in docs or DOCS:
        with pymupdf.open(pdf_path(d)) as pdf:
            out += [(d, i + 1) for i in range(pdf.page_count)]
    return out
