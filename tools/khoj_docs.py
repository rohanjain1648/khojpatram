"""Shared pieces for the write-up, deck and video generators.

One set of slide functions draws onto three backends (PIL frames, PDF, PPTX), so
the deck and the video always show the same content. Everything shown comes from
results.json and narrative.json; missing values are left out, never filled in.
"""
import functools, html, io, json, os, re, sys
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
W, H = 1280, 720
INK, MUT, LINE, BG, TINT, ACC, GREY = "#16202A", "#55616D", "#D9DEE3", "#FFFFFF", "#EAF3F2", "#0B6E69", "#82909D"
LANG = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam"}


def warn(msg):
    print("WARNING:", msg, file=sys.stderr)


# ---------------------------------------------------------------- inputs
def load(results, narrative):
    R = json.loads(Path(results).read_text(encoding="utf-8"))
    N = json.loads(Path(narrative).read_text(encoding="utf-8"))
    for k, d in (("meta", {}), ("retrieval", []), ("qa", []), ("speed", {})):
        R[k] = R.get(k) or d
    for k, d in (("title", ""), ("one_liner", ""), ("headline", ""), ("problem", ""), ("approach", []), ("findings", []),
                 ("failures", []), ("next_steps", []), ("links", {}), ("video_script", [])):
        N[k] = N.get(k) or d
    return R, N


def guard(R, out, stamp):
    """Mock data must be stamped and must never be written inside the repo."""
    if R["meta"].get("mock") and not stamp:
        sys.exit("results.json is marked mock: pass --stamp and write outside the repo")
    if stamp and ROOT in Path(out).resolve().parents:
        sys.exit("refusing to write stamped mock output inside the repo")
    Path(out).parent.mkdir(parents=True, exist_ok=True)


def std_args(ap, out):
    ap.add_argument("--results", default=str(ROOT / "results/results.json"))
    ap.add_argument("--narrative", default=str(ROOT / "results/narrative.json"))
    ap.add_argument("--out", default=str(ROOT / out))
    ap.add_argument("--img", default=str(ROOT / "docs/img"))
    ap.add_argument("--stamp", default="")


def pct(v):
    return "" if v is None else f"{100 * float(v):.0f}%"


def pretty(s):
    s = str(s or "").replace("_", " ").strip()
    for w in ("Patram", "PDF", "OCR", "HTML", "JSON", "BM25", "Markdown", "QA"): s = re.sub(rf"\b{w}\b", w, s, flags=re.I)
    return s[:1].upper() + s[1:]


def ci_note(rows, key):
    return " Lines: 95% interval." if any(r.get(key) for r in rows) else ""


def is_patram(s):
    return "patram" in str(s or "").lower()


def ret_label(r):
    bits = [pretty(r.get(k)) for k in ("reader", "chunk", "retriever") if r.get(k)]
    return " · ".join(b if i == 0 or b.split()[0].isupper() else b[0].lower() + b[1:] for i, b in enumerate(bits))


def main_lang(rows):
    langs = [r.get("lang", "en") for r in rows]
    return "en" if "en" in langs or not langs else max(set(langs), key=langs.count)


def top_retrieval(rows, lang, k):
    """Best rows by recall@3, but the best row of every reader is always kept."""
    rs = sorted((r for r in rows if r.get("lang", "en") == lang and r.get("r3") is not None), key=lambda r: -r["r3"])
    keep, seen = [], set()
    for r in rs:
        if r.get("reader") not in seen:
            seen.add(r.get("reader")); keep.append(r)
    for r in rs:
        if len(keep) >= k: break
        if r not in keep: keep.append(r)
    return sorted(keep[:k], key=lambda r: -r["r3"])


def n_of(rows):
    ns = sorted({r["n"] for r in rows if r.get("n")})
    return "" if not ns else (f"n = {ns[0]}" if len(ns) == 1 else f"n = {ns[0]} to {ns[-1]}")


def asked(lang, rows):
    return ", ".join(x for x in (f"{LANG.get(lang, lang)} questions", n_of(rows)) if x)


KEYS = {"hindi": r"hindi|language|cross-?ling|indic", "qa": r"answer|not found|abstain|abstention|cit(e|ation)|image|re-?read", "retrieval": r"retriev|recall|chunk|markdown|html|json|find|search|page"}


def match_findings(findings):
    """Give each results slide the finding that talks about it (each used once)."""
    out = {f["slide"]: f for f in findings if f.get("slide") in KEYS}  # an optional "slide" key decides
    used = {i for i, f in enumerate(findings) if f.get("slide")}
    for slide in ("hindi", "qa", "retrieval"):
        if slide in out: continue
        best = max(((len(re.findall(KEYS[slide], f"{f.get('title','')} {f.get('title','')} {f.get('text','')}", re.I)), -i) for i, f in enumerate(findings) if i not in used), default=(0, 0))
        if best[0]:
            used.add(-best[1]); out[slide] = findings[-best[1]]
    return out


# ---------------------------------------------------------------- text
FD = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def _first(*names):
    for n in names:
        for p in (FD / n, Path("/usr/share/fonts/truetype/dejavu") / n, Path("/usr/share/fonts/truetype/noto") / n):
            if p.exists(): return str(p)
    sys.exit(f"no usable font among {names}")


F_REG, F_BOLD = _first("segoeui.ttf", "DejaVuSans.ttf"), _first("segoeuib.ttf", "DejaVuSans-Bold.ttf")
INDIC = re.compile(r"[\u0900-\u0DFF]")


@functools.lru_cache(None)
def font(sz, b):
    return ImageFont.truetype(F_BOLD if b else F_REG, sz)


@functools.lru_cache(None)
def _nirmala(b):
    a = pymupdf.Archive()
    a.add(Path(_first(*(("NirmalaB.ttf", "Nirmala.ttf") if b else ("Nirmala.ttf",)), "NotoSansDevanagari-Regular.ttf")).read_bytes(), "ind.ttf")
    return a


@functools.lru_cache(4000)
def indic(word, sz, b, col, k=1):
    """Pillow and reportlab cannot shape Indic scripts here, so MuPDF (HarfBuzz) does it.
    Returns (RGBA image at k times size, width, baseline) in unscaled pixels."""
    w, h = len(word) * sz * 1.3 + 40, sz * 3
    doc = pymupdf.open(); page = doc.new_page(width=w, height=h)
    page.insert_htmlbox(pymupdf.Rect(8, sz * 0.4, w, h), f'<p style="font-family:ind;font-size:{sz}pt;color:{col};margin:0">{html.escape(word)}</p>',
                        css='@font-face{font-family:ind;src:url(ind.ttf)}', archive=_nirmala(b), scale_low=1)
    sp = [s for bl in page.get_text("dict")["blocks"] for l in bl.get("lines", []) for s in l["spans"]]
    x0, x1, base = min(s["bbox"][0] for s in sp), max(s["bbox"][2] for s in sp), sp[0]["origin"][1]
    px = page.get_pixmap(matrix=pymupdf.Matrix(k, k), alpha=True, clip=pymupdf.Rect(x0 - 2, 0, x1 + 2, h))
    im = Image.frombytes("RGBA", (px.width, px.height), px.samples)
    return im, x1 - x0, base


@functools.lru_cache(50000)
def width(word, sz, b):
    return indic(word, sz, b, INK)[1] if INDIC.search(word) else font(sz, b).getlength(word)


def wrap(text, w, sz, b=False):
    lines, sp = [], width(" ", sz, b)
    for para in str(text).split("\n"):
        cur, cw = [], 0
        for word in para.split():
            while width(word, sz, b) > w and len(word) > 4 and not INDIC.search(word):  # long URLs
                n = max(2, int(len(word) * w / width(word, sz, b)) - 1)
                if cur: lines.append(cur); cur, cw = [], 0
                lines.append([word[:n]]); word = word[n:]
            ww = width(word, sz, b)
            if cur and cw + sp + ww > w:
                lines.append(cur); cur, cw = [], 0
            cw += (sp if cur else 0) + ww; cur.append(word)
        lines.append(cur)
    return lines


def fit(text, w, h, hi, lo, b=False, lh=1.34):
    """Largest size whose wrapped text fits; below `lo`, trim and say so."""
    for sz in range(hi, lo - 1, -1):
        if len(wrap(text, w, sz, b)) * sz * lh <= h: return sz, text
    words = str(text).split()
    while words and len(wrap(" ".join(words) + " …", w, lo, b)) * lo * lh > h: words.pop()
    warn(f"text trimmed to fit: {str(text)[:60]!r}…")
    return lo, " ".join(words) + " …"


# ---------------------------------------------------------------- backends
class Base:
    def para(self, x, y, w, text, sz, b=False, col=INK, lh=1.34, align="l"):
        lines = wrap(text, w, sz, b)
        for i, ln in enumerate(lines):
            tw = sum(width(t, sz, b) for t in ln) + width(" ", sz, b) * max(0, len(ln) - 1)
            self._line(x + (w - tw if align == "r" else (w - tw) / 2 if align == "c" else 0), y + i * sz * lh + sz * 1.04, ln, sz, b, col)
        return len(lines) * sz * lh

    def block(self, x, y, w, h, text, hi, lo, b=False, col=INK, lh=1.34):
        sz, text = fit(text, w, h, hi, lo, b, lh)
        return self.para(x, y, w, text, sz, b, col, lh)

    def _runs(self, words):
        out = []
        for t in words:
            k = bool(INDIC.search(t))
            if out and not k and not out[-1][0]: out[-1][1] += " " + t
            else: out.append([k, t])
        return out

    def hbars(self, x, y, w, h, rows):
        """rows: (label, value, ci or None, highlight). Values sit in their own right-hand column."""
        lw = min(max(width(r[0], 18, False) for r in rows) + 6, w * 0.46)
        x0, x1, ax = x + lw + 12, x + w - 66, 24
        band = min((h - ax) / len(rows), 62); bar = min(22, band * 0.5)
        for t in (0, .25, .5, .75, 1):
            gx = x0 + (x1 - x0) * t
            self.line(gx, y, gx, y + band * len(rows), LINE, 1.5 if t == 0 else 1)
            self.para(gx - 40, y + band * len(rows) + 3, 80, pct(t), 15, col=MUT, align="c")
        for i, (lab, v, ci, hl) in enumerate(rows):
            cy = y + band * (i + .5); ls = 18
            while ls > 13 and len(wrap(lab, lw, ls)) * ls * 1.15 > band: ls -= 1
            nl = len(wrap(lab, lw, ls)); self.para(x, cy - nl * ls * 1.15 / 2 - ls * .08, lw, lab, ls, lh=1.15, align="r")
            bw = max(2, (x1 - x0) * v); self.rect(x0, cy - bar / 2, bw, bar, ACC if hl else GREY, r=min(4, bw / 2)); self.rect(x0, cy - bar / 2, min(4, bw), bar, ACC if hl else GREY)
            if ci and len(ci) == 2 and None not in ci:
                a, z = (x0 + (x1 - x0) * float(c) for c in ci)
                self.line(a, cy, z, cy, INK, 2); self.line(a, cy - 5, a, cy + 5, INK, 2); self.line(z, cy - 5, z, cy + 5, INK, 2)
            self.para(x1 + 6, cy - 14, 60, pct(v), 21, b=True, lh=1.2, align="r")

    def head_h(self, w, head, frac):
        return max(len(wrap(c, w * f - 10, 17)) for c, f in zip(head, frac)) * 17 * 1.15 + 10

    def table(self, x, y, w, head, rows, frac, sz=20, rh=40):
        xs = [x + w * sum(frac[:i]) for i in range(len(frac))]; hh = self.head_h(w, head, frac)
        for ci, c in enumerate(head):
            nl = len(wrap(c, w * frac[ci] - 10, 17)); self.para(xs[ci], y + hh - 7 - nl * 17 * 1.15, w * frac[ci] - 10, c, 17, col=MUT, lh=1.15, align="r" if ci else "l")
        y += hh; self.line(x, y, x + w, y, INK, 1.5)
        for r in rows:
            for ci, c in enumerate(r):
                s = sz
                while s > 13 and len(wrap(c, w * frac[ci] - 10, s)) * s * 1.15 > rh - 4: s -= 1
                nl = len(wrap(c, w * frac[ci] - 10, s)); self.para(xs[ci], y + rh / 2 - nl * s * 1.15 / 2 - 1, w * frac[ci] - 10, c, s, lh=1.15, align="r" if ci else "l")
            y += rh; self.line(x, y, x + w, y, LINE, 1)
        return y


class PilC(Base):
    def __init__(self):
        self.im = Image.new("RGB", (W, H), BG); self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, fill, r=0):
        self.d.rounded_rectangle((x, y, x + w, y + h), r, fill=fill) if r else self.d.rectangle((x, y, x + w, y + h), fill=fill)

    def line(self, x1, y1, x2, y2, col, w=1):
        self.d.line((x1, y1, x2, y2), fill=col, width=max(1, round(w)))

    def _line(self, x, base, words, sz, b, col):
        for k, t in self._runs(words):
            if k:
                im, tw, bl = indic(t, sz, b, col); self.im.paste(im, (round(x) - 2, round(base - bl)), im)
            else:
                self.d.text((x, base), t, font=font(sz, b), fill=col, anchor="ls"); tw = width(t, sz, b)
            x += tw + width(" ", sz, b)

    def image(self, im, x, y, w, h):
        im = im.convert("RGB"); s = min(w / im.width, h / im.height); im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        px, py = round(x + (w - im.width) / 2), round(y + (h - im.height) / 2)
        self.rect(px - 1, py - 1, im.width + 1, im.height + 1, LINE); self.im.paste(im, (px, py))


class PdfC(Base):
    """Draws in top-left pixel coordinates on a reportlab canvas."""
    def __init__(self, cv, height=H, ox=0, oy=0, k=1):
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        if "SU" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("SU", F_REG)); pdfmetrics.registerFont(TTFont("SUB", F_BOLD))
        self.cv, self.h, self.ox, self.oy, self.k = cv, height, ox, oy, k

    def X(self, x): return self.ox + x * self.k
    def Y(self, y): return self.oy + (self.h - y) * self.k

    def rect(self, x, y, w, h, fill, r=0):
        self.cv.setFillColor(fill); a = (self.X(x), self.Y(y + h), w * self.k, h * self.k)
        self.cv.roundRect(*a, r * self.k, stroke=0, fill=1) if r else self.cv.rect(*a, stroke=0, fill=1)

    def line(self, x1, y1, x2, y2, col, w=1):
        self.cv.setStrokeColor(col); self.cv.setLineWidth(w * self.k); self.cv.line(self.X(x1), self.Y(y1), self.X(x2), self.Y(y2))

    def _line(self, x, base, words, sz, b, col):
        from reportlab.lib.utils import ImageReader
        for k, t in self._runs(words):
            if k:
                im, tw, bl = indic(t, sz, b, col, 4); self.cv.drawImage(ImageReader(im), self.X(x - 2), self.Y(base - bl + im.height / 4), im.width / 4 * self.k, im.height / 4 * self.k, mask="auto")
            else:
                self.cv.setFillColor(col); self.cv.setFont("SUB" if b else "SU", sz * self.k); self.cv.drawString(self.X(x), self.Y(base), t); tw = width(t, sz, b)
            x += tw + width(" ", sz, b)

    def image(self, im, x, y, w, h):
        from reportlab.lib.utils import ImageReader
        s = min(w / im.width, h / im.height); iw, ih = im.width * s, im.height * s
        self.cv.drawImage(ImageReader(im.convert("RGB")), self.X(x + (w - iw) / 2), self.Y(y + (h - ih) / 2 + ih), iw * self.k, ih * self.k)


# ---------------------------------------------------------------- slides
def frame(c, title, B):
    c.block(64, 40, W - 128, 92, title, 40, 26, b=True, lh=1.18)
    return 146


def legend(c, x, y, rows):
    if len({r[3] for r in rows}) < 2: return
    c.rect(x, y + 5, 14, 14, ACC, r=3); c.para(x + 22, y, 240, "Patram reads the page", 17, col=MUT)
    c.rect(x + 232, y + 5, 14, 14, GREY, r=3); c.para(x + 254, y, 240, "Other reader", 17, col=MUT)


def items(c, x, y, w, h, its, numbered=False, hi=26, lo=15):
    """Title and text rows sized together so that all of them fit."""
    its = [(str(t or ""), str(s or "")) for t, s in its if t or s]
    if not its: return
    pad = 46 if numbered else 0
    def height(sz, gap): return sum((len(wrap(t, w - pad, sz, True)) * sz * 1.28 if t else 0) + (len(wrap(s, w - pad, sz - 3 if t else sz)) * (sz - 3 if t else sz) * 1.34 if s else 0) + gap for t, s in its) - gap
    sz = next((s for s in range(hi, lo - 1, -1) if height(s, s * .7) <= h), None)
    if sz is None:
        sz = lo; warn(f"list does not fit on its slide at size {lo}; dropping the last item"); return items(c, x, y, w, h, its[:-1], numbered, hi, lo)
    gap = min(sz * 1.3, sz * .7 + max(0, h - height(sz, sz * .7)) / max(1, len(its)))
    for i, (t, s) in enumerate(its):
        if numbered: c.para(x, y, 40, str(i + 1), sz, b=True, col=ACC, lh=1.28)
        if t: y += c.para(x + pad, y, w - pad, t, sz, b=True, lh=1.28)
        if s: y += c.para(x + pad, y, w - pad, s, sz - 3 if t else sz, col=MUT if t else INK)
        y += gap


def s_title(c, R, N, B, F):
    m = R["meta"]
    c.para(64, 60, W - 128, "Patram Innovision Hackathon · Track 2: Read, then retrieve", 22, col=ACC, b=True)
    y = 112 + c.block(64, 112, W - 128, 150, N["title"], 68, 36, b=True, lh=1.14)
    if N["one_liner"]: c.block(64, y + 10, W - 200, 84, N["one_liner"], 28, 19, col=MUT)
    if N["headline"]:
        c.rect(64, 366, W - 128, 156, TINT, r=10); c.block(94, 388, W - 188, 116, N["headline"], 36, 20, b=True, lh=1.26)
    bits = [m.get("model"), f"{m['docs']} documents" if m.get("docs") else None, f"{m['pages']} pages" if m.get("pages") else None, f"{m['questions']} questions" if m.get("questions") else None, m.get("gpu"), m.get("date")]
    c.block(64, 546, W - 128, 34, "  ·  ".join(str(b) for b in bits if b), 21, 14, col=MUT)


def s_problem(c, R, N, B, F):
    y = frame(c, "The problem", B); m = R["meta"]
    tiles = [(m.get("docs"), "documents"), (m.get("pages"), "pages read"), (m.get("questions"), "test questions"), (m.get("unanswerable"), "with no answer in the documents")]
    tiles = [t for t in tiles if t[0] is not None]
    c.block(64, y, W - 128, (B - 170 if tiles else B) - y, N["problem"], 32, 19)
    for i, (v, l) in enumerate(tiles):
        w = (W - 128) / 4; x = 64 + i * w
        c.line(x, B - 140, x + w - 28, B - 140, ACC, 3); c.para(x, B - 130, w - 28, str(v), 52, b=True, lh=1.2); c.block(x, B - 62, w - 28, 52, l, 21, 16, col=MUT, lh=1.2)


def s_approach(c, R, N, B, F):
    y = frame(c, "How it works", B); items(c, 64, y, W - 128, B - y, [("", a) for a in N["approach"]], numbered=True, hi=28)


def side(c, key, F, y, B, x=884):
    f = F.get(key)
    if f and f.get("text"): c.block(x, y + 4, W - 64 - x, B - y - 8, f["text"], 23, 15, col=INK)


def s_retrieval(c, R, N, B, F):
    lang = main_lang(R["retrieval"]); rs = top_retrieval(R["retrieval"], lang, 7)
    y = frame(c, (F.get("retrieval") or {}).get("title") or "Which reading finds the right page?", B)
    if not rs: return items(c, 64, y, W - 128, B - y, [(f.get("title"), f.get("text")) for f in N["findings"]])
    rows = [(ret_label(r), float(r["r3"]), r.get("r3_ci"), is_patram(r.get("reader"))) for r in rs]
    w = 790 if (F.get("retrieval") or {}).get("text") else W - 128
    c.block(64, y, w, 26, f"Recall@3: the evidence page is in the top 3. {asked(lang, rs)}.{ci_note(rs, 'r3_ci')}", 18, 13, col=MUT)
    legend(c, 64, y + 46, rows); c.hbars(64, y + 80, w, B - y - 84, rows); side(c, "retrieval", F, y, B)


def s_qa(c, R, N, B, F):
    lang = main_lang(R["qa"]); rs = [r for r in R["qa"] if r.get("lang", "en") == lang and r.get("acc") is not None][:5]
    y = frame(c, (F.get("qa") or {}).get("title") or "Are the answers right, and does it say “not found”?", B)
    if not rs: return items(c, 64, y, W - 128, B - y, [(f.get("title"), f.get("text")) for f in N["findings"]])
    cols = [("acc", "All"), ("answerable_acc", "Answer exists"), ("unanswerable_acc", "No answer exists"), ("false_abstain", "Wrongly “not found”"), ("cite_acc", "Right page cited")]
    cols = [(k, l) for k, l in cols if any(r.get(k) is not None for r in rs)]
    rows = [[pretty(r.get("config"))] + [pct(r.get(k)) or "–" for k, _ in cols] for r in rs]
    bars = [(pretty(r.get("config")), float(r["acc"]), r.get("acc_ci"), is_patram(r.get("config"))) for r in rs]
    tx = (F.get("qa") or {}).get("text"); w = 790 if tx else W - 128
    hb = min(50 * len(rs) + 28, 200)
    c.block(64, y, w, 26, f"Share of answers marked correct. {asked(lang, rs)}.{ci_note(rs, 'acc_ci')}", 18, 13, col=MUT)
    c.hbars(64, y + 30, w, hb, bars); ty = y + 44 + hb
    head, frac = ["How it answers"] + [l for _, l in cols], [.34] + [.66 / len(cols)] * len(cols)
    c.table(64, ty, w, head, rows, frac, sz=20, rh=min(46, (B - ty - c.head_h(w, head, frac)) / len(rows)))
    side(c, "qa", F, y, B)


def lang_rows(R):
    out = []
    for kind, rows, name, key, lab in (("ret", R["retrieval"], ret_label, "r3", "Recall@3"), ("qa", R["qa"], lambda r: pretty(r.get("config")), "acc", "Answers correct")):
        by = {}
        for r in rows:
            if r.get(key) is not None: by.setdefault(name(r), {})[r.get("lang", "en")] = r[key]
        both = [(n, v) for n, v in by.items() if len(v) > 1]
        both.sort(key=lambda t: -max(v for l, v in t[1].items() if l != "en") if any(l != "en" for l in t[1]) else 0)
        out += [(lab, n, v) for n, v in both[:4 if kind == "ret" else 3]]
    return out


def s_hindi(c, R, N, B, F):
    rows = lang_rows(R); langs = [l for l in dict.fromkeys(l for _, _, v in rows for l in v)]; langs.sort(key=lambda l: (l != "en", l)); langs = langs[:4]
    y = frame(c, (F.get("hindi") or {}).get("title") or "Hindi questions over English documents", B)
    f = F.get("hindi") or {}
    if not rows: return c.block(64, y, W - 128, B - y, f.get("text", ""), 30, 18) if f.get("text") else None
    w = 790 if f.get("text") else W - 128
    c.table(64, y, w, ["Setup", "Measure"] + [LANG.get(l, l) for l in langs], [[n, lab] + [pct(v.get(l)) or "–" for l in langs] for lab, n, v in rows], [.46, .22] + [.32 / len(langs)] * len(langs), sz=23, rh=min(64, (B - y - 52) / len(rows)))
    side(c, "hindi", F, y, B)


def s_findings(c, R, N, B, F):
    y = frame(c, "What we found", B); items(c, 64, y, W - 128, B - y, [(f.get("title"), f.get("text")) for f in N["findings"]])


def s_failures(c, R, N, B, F):
    y = frame(c, "Where it still fails", B); items(c, 64, y, W - 128, B - y, [(f.get("title"), f.get("text")) for f in N["failures"]])


def s_close(c, R, N, B, F):
    y = frame(c, "Next steps", B); L = [(k, N["links"].get(k)) for k in ("repo", "demo", "colab", "video") if N["links"].get(k)]
    items(c, 64, y, W - 128, (B - 40 * len(L) - 30 if L else B) - y, [("", s) for s in N["next_steps"]], numbered=True, hi=27)
    for i, (k, u) in enumerate(L):
        ly = B - 40 * (len(L) - i) + 4
        c.para(64, ly, 150, {"repo": "Code", "demo": "Demo", "colab": "Run it", "video": "Video"}[k], 21, b=True, col=ACC); c.block(190, ly, W - 254, 32, u, 21, 13)


SLIDES = {"title": s_title, "problem": s_problem, "approach": s_approach, "retrieval": s_retrieval, "qa": s_qa, "hindi": s_hindi, "findings": s_findings, "failures": s_failures, "close": s_close}


def has_content(key, R, N, F):
    return bool({"title": True, "problem": N["problem"], "approach": N["approach"], "retrieval": R["retrieval"], "qa": R["qa"], "hindi": lang_rows(R) or F.get("hindi"),
                 "findings": N["findings"], "failures": N["failures"], "close": N["next_steps"] or N["links"]}[key])


def shots(folder):
    """docs/img/shot_*.png by slide: a name containing the slide key wins, the rest fill in order."""
    fs = sorted(Path(folder).glob("shot_*.png")); out = {}
    for k in ("retrieval", "qa", "hindi"):
        for f in list(fs):
            if k in f.stem.lower() and k not in out: out[k] = f; fs.remove(f)
    for k in ("qa", "retrieval", "hindi"):
        if k not in out and fs: out[k] = fs.pop(0)
    return out
