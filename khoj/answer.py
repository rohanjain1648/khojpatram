"""Answer a question from retrieved pages with Patram 1.5: cite the page, or say 'Not found'."""
import json
import os
import re

from .corpus import DOCS, render

NOT_FOUND = "Not found"

ANSWER = """You are given {n} document page(s):
{listing}
Question: {q}

Answer using only these pages. Every name, year, place and condition in the question must match the page; if one does not, or the answer is not on these pages, the answer is "Not found".
Keep the answer as short as possible: a number, a name or a phrase, or a JSON list when several items are asked for. Write the answer in English.
Reply with JSON only: {{"answer": ..., "page": <number in square brackets of the page used, or null>}}"""

VERIFY = """You are given {n} document page(s):
{listing}
Question: {q}
Proposed answer: {a}

Check the proposed answer against the pages.
1. Does every name, year, place and condition in the question appear on, or agree with, these pages?
2. Is the proposed answer stated on, or directly computable from, these pages?
If both are yes reply SUPPORTED. Otherwise reply UNSUPPORTED. Reply with that one word only."""


def _listing(hits, texts=None):
    out = []
    for i, h in enumerate(hits, 1):
        title = DOCS.get(h["doc"]) or os.path.basename(h["doc"])
        out.append(f"[{i}] {title}, page {h['page']}")
        if texts is not None:
            out.append(texts[(h["doc"], h["page"])][:6000] + "\n")
    return "\n".join(out)


def answer_job(question, hits, texts=None, max_side=1280):
    """texts=None -> Patram looks at the page images again; otherwise it reads the stored transcription."""
    return {"prompt": ANSWER.format(n=len(hits), listing=_listing(hits, texts), q=question),
            "images": [] if texts is not None else [render(h["doc"], h["page"], max_side) for h in hits], "max_tokens": 200}


def verify_job(question, answer, hits, max_side=1280):
    a = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    return {"prompt": VERIFY.format(n=len(hits), listing=_listing(hits), q=question, a=a),
            "images": [render(h["doc"], h["page"], max_side) for h in hits], "max_tokens": 8}


def parse(raw, hits):
    """-> (answer, cited page dict or None). Anything unparseable is kept as text, never silently fixed."""
    m = re.search(r"\{.*\}", raw, re.S)
    ans, ref = raw.strip(), None
    if m:
        try:
            d = json.loads(m.group(0)); ans, ref = d.get("answer"), d.get("page")
        except ValueError:
            a = re.search(r'"answer"\s*:\s*(".*?"|\[.*?\]|[^,}]+)', m.group(0), re.S)
            p = re.search(r'"page"\s*:\s*"?\[?(\d+)', m.group(0))
            if a:
                ans = a.group(1).strip().strip('"')
            ref = p.group(1) if p else None
    if isinstance(ans, (int, float)):
        ans = str(ans)
    if ans in (None, "", []) or (isinstance(ans, str) and re.fullmatch(r"\W*(not (found|answerable|available|mentioned|specified)|n/?a|none|null)\W*", ans.strip(), re.I)):
        return NOT_FOUND, None
    r = re.search(r"\d+", str(ref)) if ref is not None else None
    i = int(r.group(0)) if r else 0
    return ans, ({"doc": hits[i - 1]["doc"], "page": hits[i - 1]["page"]} if 1 <= i <= len(hits) else None)
