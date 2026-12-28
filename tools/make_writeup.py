"""results.json + narrative.json -> docs/writeup.pdf. Stops with an error if it cannot fit 2 pages."""
import argparse, functools, html, io, sys, tempfile
from pathlib import Path

import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Flowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import khoj_docs as K

M = 45  # page margin in points
TMP = tempfile.TemporaryDirectory()


@functools.lru_cache(None)
def word_png(word, b, col):
    im, w, base = K.indic(word, 40, b, col, 3); box = im.getbbox()
    im = im.crop((0, box[1], im.width, box[3])); p = Path(TMP.name) / f"{abs(hash((word, b, col)))}.png"; im.save(p)
    return p.as_posix(), im.width / 3, im.height / 3, (box[3] / 3 - base)


def rich(text, fs, b=False, col=K.INK):
    """Escape text; draw Indic words as shaped images because reportlab cannot shape them here."""
    out = []
    for w in str(text or "").split():
        if K.INDIC.search(w):
            p, iw, ih, below = word_png(w, b, col); k = fs / 40
            out.append(f'<img src="{p}" width="{iw * k:.2f}" height="{ih * k:.2f}" valign="{-below * k:.2f}"/>')
        else: out.append(html.escape(w))
    s = " ".join(out)
    return f"<b>{s}</b>" if b else s


class Bars(Flowable):
    def __init__(self, rows, w, band=40): super().__init__(); self.rows, self.w, self.hpx = rows, w, band * len(rows) + 26
    def wrap(self, *_): self.k = self.w / 1000; return self.w, self.hpx * self.k
    def draw(self): K.PdfC(self.canv, self.hpx, 0, 0, self.k).hbars(0, 0, 1000, self.hpx, self.rows)


def story(R, N, s, max_rows):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.lib.fonts import addMapping
    K.PdfC(None)
    for bold, f in ((0, "SU"), (1, "SUB")): addMapping("SU", bold, 0, f); addMapping("SU", bold, 1, f)
    fs = 9.6 * s; W = A4[0] - 2 * M - 12; m = R["meta"]
    st = lambda size, **k: ParagraphStyle("x", fontName="SU", fontSize=size, leading=size * k.pop("lh", 1.34), textColor=HexColor(k.pop("col", K.INK)), **k)
    body, small, h2 = st(fs, spaceAfter=3 * s), st(7.8 * s, col=K.MUT, spaceAfter=3 * s), st(12.5 * s, col=K.ACC, spaceBefore=8 * s, spaceAfter=3 * s, lh=1.2, keepWithNext=1)
    P = lambda t, style=body, b=False: Paragraph(rich(t, style.fontSize, b, "#" + style.textColor.hexval()[2:].upper()), style)
    H = lambda t: P(t, h2, True)
    pair = lambda f: Paragraph(" ".join(x for x in (rich((f.get("title") or "").rstrip(".") + ".", fs, True) if f.get("title") else "", rich(f.get("text"), fs)) if x), body)
    def num(its): return [Table([[P(str(i), body, True), P(t)] for i, t in enumerate(its, 1)], colWidths=[15, W - 15], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")] + [(k, (0, 0), (-1, -1), 0) for k in ("LEFTPADDING", "RIGHTPADDING", "TOPPADDING", "BOTTOMPADDING")]))] if its else []

    def table(head, rows, widths, bold):
        cs, hs = st(8.2 * s, lh=1.2), st(7.6 * s, col=K.MUT, lh=1.15); r = lambda c, x: ParagraphStyle("r", parent=c, alignment=2) if x else c
        tw = sum(widths); left = sum(1 for h in head if h in ("Reader", "Search unit", "Search method", "Questions", "Setup"))
        data = [[P(h, r(hs, i >= left)) for i, h in enumerate(head)]] + [[P(c, r(cs, i >= left), ri in bold) for i, c in enumerate(row)] for ri, row in enumerate(rows)]
        return Table(data, colWidths=[W * x / tw for x in widths], style=TableStyle([("LINEBELOW", (0, 0), (-1, 0), .9, HexColor(K.INK)), ("LINEBELOW", (0, 1), (-1, -1), .4, HexColor(K.LINE)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                     ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 1.6 * s), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4 * s)]))

    ci = lambda v, c: K.pct(v) + (f" ({100 * c[0]:.0f} to {100 * c[1]:.0f})" if v is not None and c and None not in c else "") or "–"
    best = lambda rows, key: {max((i for i, r in enumerate(rows) if r.get("lang", "en") == l), key=lambda i: rows[i].get(key) or 0) for l in {r.get("lang", "en") for r in rows}}
    dash = lambda v: K.pct(v) or "–"
    S = [P(N["title"], st(21 * s, lh=1.15), True)]
    if N["one_liner"]: S.append(P(N["one_liner"], st(10.8 * s, col=K.MUT, spaceBefore=2, spaceAfter=5 * s)))
    if N["headline"]: S += [Table([[P(N["headline"], st(11.4 * s, lh=1.32), True)]], colWidths=[W], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), HexColor(K.TINT)), ("ROUNDEDCORNERS", [4] * 4), ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))]
    if N["problem"]: S += [H("Problem"), P(N["problem"])]
    if N["approach"]: S += [H("Approach")] + num(N["approach"])
    test = [f"{m['docs']} documents" if m.get("docs") else "", f"{m['pages']} pages" if m.get("pages") else "", (f"{m['questions']} questions" + (f" ({m['unanswerable']} with no answer in the documents)" if m.get("unanswerable") is not None else "")) if m.get("questions") else ""]
    run = [f"{m['model']}" if m.get("model") else "", f"on {m['gpu']}" if m.get("gpu") else "", f"{R['speed']['sec_per_page']:.1f} seconds per page" if R["speed"].get("sec_per_page") else ""]
    if R["retrieval"] or R["qa"]: S.append(H("Results"))
    line = ". ".join(x for x in ("Test set: " + ", ".join(t for t in test if t) if any(test) else "", "Model: " + ", ".join(t for t in run if t) if any(run) else "") if x)
    if line: S.append(P(line + "." + (" Ranges in brackets are 95% intervals." if any(r.get("r3_ci") or r.get("acc_ci") for r in R["retrieval"] + R["qa"]) else ""), small))
    if R["retrieval"]:
        lang = K.main_lang(R["retrieval"]); top = K.top_retrieval(R["retrieval"], lang, 6)
        S += [P(f"Finding the page: recall@3 on {K.LANG.get(lang, lang)} questions (green: Patram read the page; grey: another reader)", st(8.8 * s, spaceBefore=2, spaceAfter=3, keepWithNext=1), True),
              Bars([(K.ret_label(r), float(r["r3"]), r.get("r3_ci"), K.is_patram(r.get("reader"))) for r in top], W, 36), Spacer(1, 5 * s)]
        langs = list(dict.fromkeys(r.get("lang", "en") for r in R["retrieval"])); langs.sort(key=lambda l: l != lang); share = max(2, max_rows // len(langs)); rows = []
        for l in langs: rows += K.top_retrieval(R["retrieval"], l, share)
        S.append(table(["Reader", "Search unit", "Search method", "Questions", "n", "Recall@1", "Recall@3", "Recall@5", "MRR"],
                 [[K.pretty(r.get("reader")), K.pretty(r.get("chunk")), K.pretty(r.get("retriever")), K.LANG.get(r.get("lang", "en"), r.get("lang")), str(r.get("n") or "–"), dash(r.get("r1")), ci(r.get("r3"), r.get("r3_ci")), dash(r.get("r5")), f"{r['mrr']:.2f}" if r.get("mrr") is not None else "–"] for r in rows], [20, 15, 14, 10, 6, 10, 17, 10, 7], best(rows, "r3")))
        if len(rows) < len(R["retrieval"]): S.append(P(f"Best {len(rows)} of {len(R['retrieval'])} setups, keeping the best one for each reader. The rest are in results/results.json.", small))
    if R["qa"]:
        S += [KeepTogether([P("Answering with a page citation", st(8.8 * s, spaceBefore=5 * s, spaceAfter=1), True),
              table(["Setup", "Questions", "n", "Correct", "Answer exists", "No answer exists", "Wrongly “not found”", "Right page cited"],
              [[K.pretty(r.get("config")), K.LANG.get(r.get("lang", "en"), r.get("lang")), str(r.get("n") or "–"), ci(r.get("acc"), r.get("acc_ci")), dash(r.get("answerable_acc")), dash(r.get("unanswerable_acc")), dash(r.get("false_abstain")), dash(r.get("cite_acc"))] for r in R["qa"]], [25, 11, 6, 17, 11, 15, 14, 11], best(R["qa"], "acc"))])]
    if N["findings"]: S += [H("What we found")] + [pair(f) for f in N["findings"]]
    if N["failures"]: S += [H("Where it fails")] + [pair(f) for f in N["failures"]]
    if N["next_steps"]: S += [H("Next steps")] + num(N["next_steps"])
    L = [(l, N["links"].get(k)) for k, l in (("repo", "Code"), ("demo", "Demo"), ("colab", "Run it"), ("video", "Video")) if N["links"].get(k)]
    if L: S += [H("Links")] + [Paragraph(f'<b>{l}:</b> <a href="{html.escape(u)}" color="{K.ACC}">{html.escape(u)}</a>', body) for l, u in L]
    return S


def main():
    ap = argparse.ArgumentParser(); K.std_args(ap, "docs/writeup.pdf"); a = ap.parse_args()
    R, N = K.load(a.results, a.narrative); K.guard(R, a.out, a.stamp)

    def page(cv, doc):
        if a.stamp: cv.setFillColor(HexColor("#B42318")); cv.setFont("SUB", 11); cv.drawRightString(A4[0] - M, A4[1] - 24, a.stamp + " DATA, NOT RESULTS")
        cv.setFillColor(HexColor(K.MUT)); cv.setFont("SU", 7.5); cv.drawRightString(A4[0] - M, 20, f"Page {doc.page}")

    for rows in (12, 8, 6):
        for s in (1.08, 1.04, 1, .96, .92, .88, .84, .8):
            buf = io.BytesIO(); d = SimpleDocTemplate(buf, pagesize=A4, leftMargin=M, rightMargin=M, topMargin=34, bottomMargin=32, title=N["title"], author="")
            d.build(story(R, N, s, rows), onFirstPage=page, onLaterPages=page); n = pymupdf.open(stream=buf.getvalue(), filetype="pdf").page_count
            if n <= 2:
                Path(a.out).write_bytes(buf.getvalue()); print(f"wrote {a.out}: {n} page(s), text size {9.6 * s:.1f}pt, up to {rows} retrieval rows"); return
    sys.exit(f"ERROR: the write-up needs {n} pages even at the smallest size; shorten narrative.json")


if __name__ == "__main__":
    main()
