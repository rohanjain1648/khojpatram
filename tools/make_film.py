"""KhojPatram demo film (1280x720, under 170 s). Every number shown is read from results.json; missing values drop their element.

python tools/make_film.py --results results/results.json --narrative results/narrative.json --out docs/film.mp4
"""
import argparse
import asyncio
import html
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one buffer per process instead of one per core
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
W, H, FPS, SR = 1280, 720, 30, 48000
INK, MUTE, ACC, DARK = (243, 240, 232), (158, 166, 178), (255, 176, 59), (22, 27, 35)
G, P, F, C = "afe620b9beac86c1027b96d31d396407.pdf", "05-03-18-political-release.pdf", "e79deb02a0c0e87511080836c5d4347b.pdf", "8dfc21ec151fb9d3578fc32d5c4e5df9.pdf"
HERO, BOX = (G, 8), (0.525, 0.098, 0.90, 0.295)  # bankers block on the annual-report page
PILE = [(P, 5), (F, 5), (C, 8), (G, 9), (F, 12), (P, 10), (C, 10), (G, 2), (F, 1), (G, 20), (P, 1), (G, 8)]
Q_HI, Q_EN = "गॉडफ्रे फिलिप्स इंडिया लिमिटेड से जुड़े बैंकरों के नाम क्या हैं?", "Who are the bankers of Godfrey Phillips India Limited?"
READERS = {"patram_md": "Patram 1.5, Markdown", "patram_html": "Patram 1.5, HTML", "patram_json": "Patram 1.5, JSON", "pdf_text": "PDF text layer", "tesseract": "Tesseract OCR"}
FONTS = {"b": "segoeuib.ttf", "s": "seguisb.ttf", "r": "segoeui.ttf", "m": "consola.ttf"}
FD = "C:/Windows/Fonts/"
DEV = re.compile("[\u0900-\u097f]")

# ---------------------------------------------------------------- small maths
def clip(x, a=0.0, b=1.0): return a if x < a else b if x > b else x
def seg(t, a, b): return clip((t - a) / (b - a))
def io(x): x = clip(x); return x * x * x * (x * (6 * x - 15) + 10)
def eo(x): return 1 - (1 - clip(x)) ** 3
def mix(a, b, k): return a + (b - a) * k

# ---------------------------------------------------------------- drawing: textures are premultiplied RGBA uint8
def tint(a, color):
    out = np.empty(a.shape + (4,), np.uint8)
    for i in range(3):
        out[..., i] = a.astype(np.uint16) * color[i] // 255
    out[..., 3] = a
    return out

def blend(d, s, k=1.0):
    if k <= 0.004:
        return
    if k < 0.996:
        s = cv2.convertScaleAbs(s, alpha=k)
    inv = 255 - s[..., 3]
    d[:] = cv2.add(cv2.multiply(d, cv2.merge([inv, inv, inv]), scale=1 / 255.0), s[..., :3])

def blit(c, s, x, y, k=1.0, ax=0.0, ay=0.0):
    h, w = s.shape[:2]; x, y = int(round(x - ax * w)), int(round(y - ay * h))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 > x0 and y1 > y0:
        blend(c[y0:y1, x0:x1], s[y0 - y:y1 - y, x0 - x:x1 - x], k)

def quad(c, s, pts, k=1.0):
    pts = np.float32(pts); h, w = s.shape[:2]
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int), 0); x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int), (W, H))
    if x1 - x0 < 2 or y1 - y0 < 2 or k <= 0.004:
        return
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), pts - np.float32([x0, y0]))
    blend(c[y0:y1, x0:x1], cv2.warpPerspective(s, m, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR), k)

def add(c, s, x, y, k=1.0):
    h, w = s.shape[:2]; x, y = int(x - w / 2), int(y - h / 2)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 > x0 and y1 > y0 and k > 0.01:
        c[y0:y1, x0:x1] = cv2.add(c[y0:y1, x0:x1], cv2.convertScaleAbs(s[y0 - y:y1 - y, x0 - x:x1 - x], alpha=k))

@lru_cache(None)
def font(k, size): return ImageFont.truetype(FD + FONTS[k], size)

@lru_cache(4096)
def hindi(s, size, color, width=1500, f="NirmalaB.ttf"):
    import pymupdf
    d = pymupdf.open(); p = d.new_page(width=width, height=size * 9)
    css = "@font-face{font-family:nir;src:url(%s);} *{font-family:nir;font-size:%dpx;color:rgb(%d,%d,%d);margin:0;padding:0;line-height:1.45}" % ((f, size) + color)
    p.insert_htmlbox(p.rect, "<p>" + html.escape(s) + "</p>", css=css, archive=pymupdf.Archive("C:/Windows/Fonts"))
    x = p.get_pixmap(alpha=True); a = np.frombuffer(x.samples, np.uint8).reshape(x.h, x.w, 4)
    cols, rows = np.where(a[..., 3].any(0))[0], np.where(a[..., 3].any(1))[0]
    return a[:(rows[-1] + 4) if len(rows) else size, :(cols[-1] + 3) if len(cols) else 4].copy()

@lru_cache(4096)
def text(s, size, color=INK, f="b"):
    if DEV.search(s):
        return hindi(s, size, color)
    ft = font(f, size); a, de = ft.getmetrics()
    im = Image.new("L", (max(2, int(ft.getlength(s)) + 6), a + de + 4), 0)
    ImageDraw.Draw(im).text((1, 0), s, font=ft, fill=255)
    return tint(np.asarray(im), color)

def lines(s, size, width, f):
    ft, out = font(f, size), []
    for part in s.split("\n"):
        cur = ""
        for w in part.split(" "):
            while ft.getlength(w) > width and len(w) > 4:
                w = w[:-2]
            n = (cur + " " + w).strip()
            if ft.getlength(n) > width and cur:
                out.append(cur); cur = w
            else:
                cur = n
        out.append(cur)
    return out

@lru_cache(1024)
def para(s, size, color, width, f="r", most=12, lead=1.32):
    if DEV.search(s):
        return hindi(s, size, color, width)
    ls = lines(s, size, width, f)
    if len(ls) > most:
        ls = ls[:most]; ls[-1] = ls[-1][:-3].rstrip() + "..."
    im = Image.new("L", (width + 8, int(len(ls) * size * lead + size * 0.6)), 0); d = ImageDraw.Draw(im)
    for i, l in enumerate(ls):
        d.text((1, int(i * size * lead)), l, font=font(f, size), fill=255)
    return tint(np.asarray(im), color)

@lru_cache(512)
def panel(w, h, r=18, fill=DARK, alpha=235, edge=None):
    im = Image.new("L", (w * 2, h * 2), 0); ImageDraw.Draw(im).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), r * 2, fill=alpha)
    a = tint(np.asarray(im.resize((w, h), Image.LANCZOS)), fill)
    if edge:
        im = Image.new("L", (w * 2, h * 2), 0); ImageDraw.Draw(im).rounded_rectangle((2, 2, w * 2 - 3, h * 2 - 3), r * 2, outline=255, width=4)
        blend4(a, tint(np.asarray(im.resize((w, h), Image.LANCZOS)), edge))
    return a

def blend4(d, s):
    inv = (255 - s[..., 3:4]).astype(np.uint16)
    d[:] = np.minimum(255, s.astype(np.uint16) + d.astype(np.uint16) * inv // 255).astype(np.uint8)

@lru_cache(64)
def glow(r, color=ACC):
    y, x = np.mgrid[-r:r, -r:r]; g = np.exp(-(x * x + y * y) / (2 * (r / 2.6) ** 2))
    return np.uint8(g[..., None] * np.array(color))

def card(rgb, pad=46, r=6):
    """Page image -> texture with a soft shadow, plus half and quarter sizes to avoid shimmer."""
    h, w = rgb.shape[:2]; k = h / 1000.0; pad = int(pad * k)
    a = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8); cv2.rectangle(a, (pad, pad + int(10 * k)), (pad + w, pad + h + int(10 * k)), 170, -1)
    a = cv2.GaussianBlur(a, (0, 0), 15 * k); t = np.zeros(a.shape + (4,), np.uint8); t[..., 3] = a
    t[pad:pad + h, pad:pad + w, :3] = rgb; t[pad:pad + h, pad:pad + w, 3] = 255
    out = [t]
    while out[-1].shape[0] > 260:
        out.append(cv2.resize(out[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    return {"mips": out, "w": w, "h": h, "pad": pad}

def draw_card(c, cd, cx, cy, h, rx=0, ry=0, rz=0, k=1.0, f=1500, dim=1.0):
    """Page card in 3D. h is its height on screen; angles are in degrees. Returns a mapper from page (u,v) to screen."""
    s = h / cd["h"]; ax, ay, az = (math.radians(a) for a in (rx, ry, rz))
    def proj(u, v):
        x, y, z = (u - .5) * cd["w"] * s, (v - .5) * cd["h"] * s, 0.0
        x, y = x * math.cos(az) - y * math.sin(az), x * math.sin(az) + y * math.cos(az)
        x, z = x * math.cos(ay), x * math.sin(ay)
        y, z = y * math.cos(ax) - z * math.sin(ax), y * math.sin(ax) + z * math.cos(ax)
        q = f / (f + z); return cx + x * q, cy + y * q
    lvl = min(len(cd["mips"]) - 1, max(0, int(math.log2(max(1.0, 1 / max(s, 1e-3))))))
    t = cd["mips"][lvl]; pu, pv = cd["pad"] / cd["w"], cd["pad"] / cd["h"]
    if dim < 0.995:
        t = t.copy(); t[..., :3] = cv2.convertScaleAbs(t[..., :3], alpha=dim)
    quad(c, t, [proj(-pu, -pv), proj(1 + pu, -pv), proj(1 + pu, 1 + pv), proj(-pu, 1 + pv)], k)
    return proj

def outline(c, proj, box, p, color=ACC, th=4):
    """Draw a box around an evidence region, p = 0..1 of its length."""
    u0, v0, u1, v1 = box; pts = [proj(u0, v0), proj(u1, v0), proj(u1, v1), proj(u0, v1), proj(u0, v0)]
    ln = [math.dist(a, b) for a, b in zip(pts, pts[1:])]; left = sum(ln) * io(p)
    for a, b, l in zip(pts, pts[1:], ln):
        if left <= 0:
            break
        q = min(1, left / l); left -= l
        cv2.line(c, (int(a[0]), int(a[1])), (int(mix(a[0], b[0], q)), int(mix(a[1], b[1], q))), color, th, cv2.LINE_AA)

def sweep(c, p, strength=.33):
    if 0 < p < 1:
        off = int(mix(0, SWEEP.shape[1] - W, 1 - p)); c[:] = cv2.add(c, cv2.convertScaleAbs(SWEEP[:, off:off + W], alpha=strength))

def words(c, s, x, y, size, t, color=INK, f="b", gap=.06, k=1.0, center=False):
    """Words rise and fade in one after another."""
    ws = [text(w, size, color, f) for w in s.split(" ")]; sp = size * .27; tot = sum(w.shape[1] for w in ws) + sp * (len(ws) - 1)
    if center:
        x -= tot / 2
    for i, w in enumerate(ws):
        q = eo(seg(t, i * gap, i * gap + .55)); blit(c, w, x, y + (1 - q) * 26, q * k); x += w.shape[1] + sp

def tick(c, x, y, p, r=20):
    cv2.circle(c, (int(x), int(y)), r, ACC, 3, cv2.LINE_AA)
    a, b, d = (x - .45 * r, y + .02 * r), (x - .1 * r, y + .38 * r), (x + .5 * r, y - .36 * r)
    q = clip(p * 2); cv2.line(c, (int(a[0]), int(a[1])), (int(mix(a[0], b[0], q)), int(mix(a[1], b[1], q))), ACC, 4, cv2.LINE_AA)
    if p > .5:
        q = clip(p * 2 - 1); cv2.line(c, (int(b[0]), int(b[1])), (int(mix(b[0], d[0], q)), int(mix(b[1], d[1], q))), ACC, 4, cv2.LINE_AA)

# ---------------------------------------------------------------- per-process state
X, SWEEP, VIG, BACK, CARDS = {}, None, None, None, {}

def setup(cfg):
    global SWEEP, VIG, BACK
    cv2.setNumThreads(1)
    with open(cfg, encoding="utf8") as f:
        X.update(json.load(f))
    yy, xx = np.ogrid[0:H, 0:3 * W]; d = ((xx - 1.5 * W + (yy - H / 2) * .45) / 150).astype(np.float32); d = np.exp(-d * d)
    SWEEP = cv2.merge([np.uint8(d * k) for k in (255, 236, 205)])
    yy, xx = np.ogrid[0:H, 0:W]; v = np.uint8(np.clip(1.06 - 0.62 * np.hypot((xx - W / 2) / W, (yy - H / 2) / H).astype(np.float32) ** 2.1, 0, 1) * 255); VIG = cv2.merge([v, v, v])
    yy, xx = np.ogrid[0:H + 80, 0:W + 480]; g = np.exp(-(((xx - 620) / 760) ** 2 + ((yy - 250) / 430) ** 2)).astype(np.float32); g2 = np.exp(-(((xx - 1400) / 520) ** 2 + ((yy - 640) / 330) ** 2)).astype(np.float32)
    nz = np.random.default_rng(1).normal(0, .8, g.shape).astype(np.float32); BACK = cv2.merge([np.uint8(np.clip(z + g * p + g2 * q + nz, 0, 255)) for z, p, q in ((9, 19, 26), (12, 27, 18), (17, 40, 9))])
    for name, path in X["tex"].items():
        CARDS[name] = card(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))

def pg(k): return CARDS[f"{k[0][:6]}_{k[1]}"]

def base(t, shift=0.0):
    ox = int(clip(240 + shift + 60 * math.sin(t * .11), 0, 470)); return BACK[40:40 + H, ox:ox + W].copy()

def dust(c, t, k=1.0, n=42):
    r = np.random.default_rng(7).random((n, 5))
    for a, b, s, v, h in r:
        x = (a * 1.2 * W + 26 * math.sin(t * .3 + h * 9) + t * (6 + 16 * s)) % (W * 1.1) - 40; y = (b * H - t * (4 + 13 * v)) % (H + 60) - 30
        add(c, glow(int(3 + 9 * s * s), (255, 214, 160)), x, y, k * (.16 + .3 * v) * (.6 + .4 * math.sin(t * (.6 + s) + h * 6)))

# ---------------------------------------------------------------- scenes: f(canvas time, duration) -> frame
def pile(c, t, spread=0.0, k=1.0, dim=1.0):
    rnd = np.random.default_rng(3).random((len(PILE), 5))
    for i, key in enumerate(PILE):
        q = eo(seg(t, .16 * i, .16 * i + 1.0)); a = rnd[i]
        if q <= 0:
            continue
        x = W / 2 + (a[0] - .5) * 620 + spread * (a[0] - .5) * 2600; y = 392 + (a[1] - .5) * 150 + spread * (a[1] - .5) * 900
        draw_card(c, pg(key), mix(W / 2 + (a[2] - .5) * 2300, x, q), mix(-420, y, q), mix(900, 372 + 16 * i, q) * (1 + .012 * t), rx=mix(70, 30, q), rz=mix((a[3] - .5) * 160, (a[3] - .5) * 46, q), ry=mix(50, 0, q), k=min(1, q * 2) * k, dim=dim)

def clusters(s):
    out = []
    for ch in s:
        if out and (unicodedata.category(ch)[0] == "M" or out[-1][-1] == "\u094d"):
            out[-1] += ch
        else:
            out.append(ch)
    return out

def s_title(t, d):
    c = base(t); a, z = X["type_at"], X["reveal_at"]; out = io(seg(t, z - .3, z + .7)); dimq = io(seg(t, a - .9, a - .1))
    pile(c, t, out * .42, 1 - .8 * out, mix(1, .34, dimq)); dust(c, t)
    q = io(seg(t, a - .6, a)) * (1 - io(seg(t, z - .35, z + .15)))
    if q > 0:
        blit(c, panel(1010, 112, 56, (247, 244, 236), 255), W / 2, 344 + 30 * (1 - q), q, .5, .5)
        cv2.circle(c, (196, 340 + int(30 * (1 - q))), 15, mixc((247, 244, 236), (90, 96, 106), q), 4, cv2.LINE_AA); cv2.line(c, (207, 351 + int(30 * (1 - q))), (219, 363 + int(30 * (1 - q))), mixc((247, 244, 236), (90, 96, 106), q), 5, cv2.LINE_AA)
        cl = clusters(Q_HI); n = int(clip((t - a) / X["type_len"]) * len(cl)); s = "".join(cl[:n]).rstrip(); w = 0
        if s:
            tx = text(s, 31, (26, 30, 38)); w = tx.shape[1]; blit(c, tx, 244, 296 + 30 * (1 - q), q)
        if n < len(cl) or (t * 1.6) % 1 < .55:
            cv2.line(c, (250 + w, 322), (250 + w, 366), mixc((247, 244, 236), (214, 130, 20), q), 3)
        blit(c, text(Q_EN, 25, INK, "s"), W / 2, 424, q * eo(seg(t, a + X["type_len"], a + X["type_len"] + .5)), .5)
    if t > z:
        u = t - z; blit(c, glowtext("KhojPatram", 118), W / 2, 250, eo(u / .6), .5); quadtext(c, "KhojPatram", 118, W / 2, 250, 1 + .05 * (1 - eo(u / 1.2)), eo(u / .5))
        words(c, "Read the page. Retrieve it. Look again.", W / 2, 486, 36, u - .35, INK, "s", center=True); sweep(c, (u - .3) / 1.3, .5)
    return c

def mixc(a, b, k): return tuple(int(mix(p, q, k)) for p, q in zip(a, b))

@lru_cache(16)
def glowtext(s, size):
    a = text(s, size); p = np.pad(a[..., 3], ((60, 60), (60, 60))); g = cv2.GaussianBlur(p, (0, 0), 24); g = np.uint8(g * .55)
    return tint(g, ACC)[60 - 60:, :]

def quadtext(c, s, size, x, y, sc, k):
    a = text(s, size); h, w = a.shape[:2]; x0, y0 = x - w * sc / 2, y + 60 - h * (sc - 1) / 2
    quad(c, a, [(x0, y0), (x0 + w * sc, y0), (x0 + w * sc, y0 + h * sc), (x0, y0 + h * sc)], k)

def s_problem(t, d):
    c = base(t, -60); q = eo(t / 1.1 + .25); dust(c, t, .8)
    pr = draw_card(c, pg(HERO), mix(-300, 352, q), 372, 640 + 10 * t, ry=mix(48, 13 - t * .5, q), rz=mix(-10, -1.5, q)); outline(c, pr, BOX, seg(t, 2.3, 3.4)); sweep(c, (t - 1.0) / 1.6, .3)
    words(c, "You can see the names.", 640, 128, 44, t - .7); words(c, "Text search cannot.", 640, 184, 44, t - 1.3, ACC)
    k = eo(seg(t, 3.4, 4.2)); blit(c, panel(560, 212, 16, DARK, 240), 640 + 60 * (1 - k), 284, k)
    blit(c, text("Text stored in this PDF page", 21, MUTE, "s"), 668 + 60 * (1 - k), 300, k)
    n = int(max(0, t - 4.2) * 42); y = 344
    for l in X["layer"]:
        if n > 0:
            blit(c, text(l[:n], 17, INK, "m"), 668, y)
        n -= len(l); y += 36
    k = eo(seg(t, 6.6, 7.3))
    blit(c, panel(560, 74, 16, (52, 36, 14), 245, ACC), 640, 520 + 20 * (1 - k), k); blit(c, text('Search "bankers": no match', 28, INK, "s"), 668, 536 + 20 * (1 - k), k)
    return c

# --- workflow stations; dx slides them past the camera
def st_page(c, t, d, dx):
    for i, key in enumerate(((F, 12), (P, 5), (C, 8), (G, 9))):
        draw_card(c, pg(key), 210 + 285 * i + dx * .7, 372 + (14 if i % 2 else -18), 330, ry=24 - 16 * i, k=.9 * eo(t / .8 + .3), dim=.32)
    q = eo(t / 1.2 + .2); draw_card(c, pg(HERO), W / 2 + dx, 384, 500, ry=mix(60, -9 + 3 * t, q), rx=mix(18, 3, q)); sweep(c, (t - .5) / 1.4, .32)

def st_read(c, t, d, dx):
    pr = draw_card(c, pg(HERO), 300 + dx, 384, 500, ry=12); p = clip((t - .3) / max(1.5, d - 1.0)); a, b = pr(0, p), pr(1, p)
    if 0 < p < 1:
        cv2.line(c, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), ACC, 3, cv2.LINE_AA)
        for i in range(12):
            add(c, glow(26), mix(a[0], b[0], i / 11), mix(a[1], b[1], i / 11), .5)
    md = X.get("md")
    if md:
        blit(c, panel(690, 476, 16, DARK, 240), 540 + dx, 146); blit(c, text("Markdown written by Patram 1.5", 20, MUTE, "s"), 566 + dx, 160)
        for i, l in enumerate(md[:17]):
            k = eo(seg(t, .4 + p_line(i, d), .8 + p_line(i, d))); blit(c, text(l, 18, ACC if l.startswith("#") else INK, "m"), 566 + dx + 18 * (1 - k), 198 + i * 24.5, k)
    else:
        words(c, "Patram 1.5 reads", 600 + dx, 300, 50, t - .4); words(c, "the picture, not the file", 600 + dx, 364, 50, t - .8, ACC)

def p_line(i, d): return i / 17 * max(1.2, d - 1.6)

def st_chunk(c, t, d, dx):
    ch = X.get("chunks") or ["", "", ""]
    for i, s in enumerate(ch[:3]):
        q = eo(seg(t, .1 + .28 * i, .95 + .28 * i)); x = 116 + 362 * i + dx * (1 + .06 * i); y = 176 + 24 * (i % 2) + 70 * (1 - q)
        blit(c, panel(334, 390, 16, DARK, 245), x, y, q); blit(c, panel(92, 34, 17, ACC, 255), x + 22, y + 20, q); blit(c, text("page 8", 19, (30, 22, 8), "b"), x + 38, y + 23, q)
        if s:
            blit(c, para(s, 19, INK, 288, "r", 11), x + 24, y + 72, q)

def st_search(c, t, d, dx):
    blit(c, panel(420, 128, 18, (247, 244, 236), 255), 70 + dx, 314); blit(c, para(Q_HI, 23, (26, 30, 38), 372), 94 + dx, 332)
    grid = PILE[:12]
    for i, key in enumerate(grid):
        x, y = 890 + (i % 4) * 100 + dx, 236 + (i // 4) * 146; hit = key == HERO or i in (3, 9); k = eo(seg(t, 1.5, 2.3)) if hit else 0
        if k:
            add(c, glow(92), x, y, .55 * k)
        draw_card(c, pg(key), x, y, 122 + 10 * k, dim=mix(.5, 1, k) if hit else .42)
    for j, (lab, yy) in enumerate((("Exact words (BM25)", 192), ("Meaning (vectors)", 528))):
        q = eo(seg(t, .15 + .3 * j, .8 + .3 * j)); blit(c, text(lab, 25, ACC if j else INK, "s"), 668 + dx, yy, q, .5)
        for i in range(26):
            u = ((t * .42 + i / 26) % 1) * clip(t * .9); bx, by = bez((490 + dx, 378), (610 + dx, 230 + 300 * j), (740 + dx, 230 + 300 * j), (845 + dx, 372), u)
            add(c, glow(9, ACC if j else (200, 214, 235)), bx, by, q * (.35 + .65 * math.sin(math.pi * clip(u))))

def bez(a, b, c_, d, u):
    v = 1 - u; return tuple(v ** 3 * a[i] + 3 * v * v * u * b[i] + 3 * v * u * u * c_[i] + u ** 3 * d[i] for i in (0, 1))

def st_top(c, t, d, dx):
    top = X.get("top"); keys = [tuple(k) for k in top] if top else [HERO, (G, 9), (G, 20)]
    for i in (2, 1, 0):
        q = eo(seg(t, .1 + .22 * i, 1.0 + .22 * i)); x = W / 2 + (0, 330, -330)[i] + dx; h = (440, 350, 350)[i]
        if i == 0:
            add(c, glow(330), x, 390, .32 * q)
        draw_card(c, pg(keys[i]), x, mix(800, 392 if i else 380, q), h, ry=(0, -16, 16)[i], dim=1 if i == 0 else .72)
    sweep(c, (t - .9) / 1.3, .26)

def st_look(c, t, d, dx):
    draw_card(c, pg(HERO), W / 2 + dx, 420, 700, dim=.62); q = io(seg(t, .2, 1.7)); u, v = mix(.12, (BOX[0] + BOX[2]) / 2, q), mix(.75, (BOX[1] + BOX[3]) / 2, q)
    x, y = W / 2 + dx + (u - .5) * 700 * pg(HERO)["w"] / pg(HERO)["h"], 420 + (v - .5) * 700; y = max(y, 262); R = 178
    cd = pg(HERO); s = cd["h"] / 700 / 1.75; m = cd["mips"][0]; cx, cy = cd["pad"] + u * cd["w"], cd["pad"] + v * cd["h"]
    M = np.float32([[s, 0, cx - R * s], [0, s, cy - R * s]]); z = cv2.warpAffine(m, M, (2 * R, 2 * R), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    yy, xx = np.mgrid[-R:R, -R:R]; a = np.uint8(np.clip(R - 2 - np.hypot(xx, yy), 0, 1) * 255); z = z.copy(); z[..., 3] = 255; z = cv2.multiply(z, cv2.merge([a] * 4), scale=1 / 255.0)
    add(c, glow(290), x, y, .35); blit(c, z, x, y, 1, .5, .5); cv2.circle(c, (int(x), int(y)), R, ACC, 5, cv2.LINE_AA)

def st_check(c, t, d, dx):
    pr = draw_card(c, pg(HERO), 290 + dx, 384, 500, ry=10); outline(c, pr, BOX, 1, th=3)
    for i, s in enumerate(("Every name, year and place in the question agrees with the page", "The answer is stated on the page, or follows directly from it")):
        q = eo(seg(t, .2 + .7 * i, .9 + .7 * i)); y = 236 + 150 * i; blit(c, panel(690, 118, 16, DARK, 240), 530 + dx + 40 * (1 - q), y, q)
        if q > .5:
            tick(c, 580 + dx, y + 59, seg(t, .9 + .7 * i, 1.5 + .7 * i))
        blit(c, para(s, 25, INK, 560, "s", 2), 624 + dx + 40 * (1 - q), y + 24, q)

def st_answer(c, t, d, dx):
    rec = X.get("rec"); q = eo(t / .8); k = eo(seg(t, .8, 1.6))
    blit(c, panel(560, 330, 20, (247, 244, 236), 255), 66 + dx, 206 + 40 * (1 - q), q); blit(c, text("Answer, with its page", 34, (26, 30, 38)), 98 + dx, 226 + 40 * (1 - q), q)
    if rec:
        blit(c, para(rec["answer"], 23, (40, 45, 54), 494, "r", 5), 98 + dx, 286 + 40 * (1 - q), q)
    blit(c, panel(494, 50, 25, ACC, 255), 98 + dx, 462 + 40 * (1 - q), q); blit(c, text("Godfrey Phillips India, page 8", 23, (30, 22, 8), "b"), 122 + dx, 470 + 40 * (1 - q), q)
    blit(c, panel(530, 330, 20, DARK, 245, MUTE), 684 + dx, 206 + 40 * (1 - k), k); blit(c, text('or "Not found"', 34, INK), 716 + dx, 226 + 40 * (1 - k), k)
    blit(c, para("When no page supports an answer, it says so instead of guessing.", 26, MUTE, 460), 716 + dx, 290 + 40 * (1 - k), k)

STEPS = {"page": (st_page, "Every page becomes an image"), "read": (st_read, "Patram 1.5 reads it"), "chunk": (st_chunk, "Chunks keep table headers"), "search": (st_search, "Two searches, one ranking"),
         "top": (st_top, "The best pages rise"), "look": (st_look, "Patram looks again"), "check": (st_check, "The evidence check"), "answer": (st_answer, "A cited answer, or none")}

def s_approach(t, d):
    st = X["steps"]; cam = sum(io(seg(t, s["a"] - .4, s["a"] + .4)) for s in st[1:]); c = base(t, -90 + 40 * cam); dust(c, t, .7)
    for i, s in enumerate(st):
        dx = (i - cam) * W * 1.04
        if abs(dx) < W * 1.02:
            STEPS[s["key"]][0](c, max(0, t - s["a"] + .15), s["b"] - s["a"], dx)
    i = int(round(cam)); s = st[i]; q = 1 - min(1, abs(cam - i) * 2.4)
    shade = c[0:118].copy(); c[0:118] = cv2.convertScaleAbs(shade, alpha=.55); blit(c, text(STEPS[s["key"]][1], 44), 66 + (i - cam) * 260, 34, q)
    n = len(st); x0, x1 = 890, 1214; cv2.line(c, (x0, 64), (x1, 64), (70, 78, 90), 3, cv2.LINE_AA); cv2.line(c, (x0, 64), (int(x0 + (x1 - x0) * cam / max(1, n - 1)), 64), ACC, 3, cv2.LINE_AA)
    for j in range(n):
        cv2.circle(c, (int(x0 + (x1 - x0) * j / max(1, n - 1)), 64), 9 if j == i else 6, ACC if j <= cam + .3 else (70, 78, 90), -1, cv2.LINE_AA)
    return c

def s_shots(t, d):
    c = base(t); dust(c, t); n = len(X["shots"]); words(c, "The real run", W / 2, 40, 44, t - .2, center=True)
    for i, k in enumerate(X["shots"]):
        q = eo(seg(t, .15 + .4 * i, 1.2 + .4 * i)); draw_card(c, CARDS[k], mix(W + 500, W / 2 + (i - (n - 1) / 2) * 390, q), 372, min(470, 760 * CARDS[k]["h"] / CARDS[k]["w"]) * (1 + .01 * t), ry=mix(50, (i - (n - 1) / 2) * -12, q))
    return c

def s_evidence(t, d):
    c = base(t); cd = pg(HERO); q = io(seg(t, .3, 3.6)); h = mix(700, 1720, q) * (1 + .006 * t); u, v = (BOX[0] + BOX[2]) / 2, (BOX[1] + BOX[3]) / 2; w = h * cd["w"] / cd["h"]
    rec = X.get("rec"); tx = 420 if rec else W / 2; cx, cy = mix(W / 2, tx - (u - .5) * w, q), mix(420, 372 - (v - .5) * h, q)
    pr = draw_card(c, cd, cx, cy, h, ry=mix(0, 4 * math.sin(t * .4), q), dim=.94); outline(c, pr, BOX, seg(t, 2.9, 4.1), th=5); sweep(c, (t - 3.6) / 1.5, .28)
    if rec:
        k = eo(seg(t, 4.0, 4.8)); x = 822 + 70 * (1 - k); an = para(rec["answer"], 24, INK, 364, "s", 8); hh = 176 + an.shape[0]; blit(c, panel(420, hh, 20, (13, 17, 23), 246), x, 150, k); blit(c, para("Recorded answer from the Patram 1.5 GPU run", 20, ACC, 364, "s"), x + 28, 172, k)
        blit(c, an, x + 28, 240, k); blit(c, text("Cited: page 8", 24, ACC, "b"), x + 28, 150 + hh - 58, k)
    return c

def bars(c, t, title, sub, rows, note):
    words(c, title, 66, 40, 46, t - .1); blit(c, text(sub, 24, MUTE, "s"), 68, 104, eo(seg(t, .5, 1.1))); n = len(rows); step = min(84, 380 / max(1, n)); th = int(step * .5); x0, x1 = 470, 1130
    for g in (0, .25, .5, .75, 1):
        x = int(mix(x0, x1, g)); cv2.line(c, (x, 168), (x, int(172 + step * n)), (44, 51, 62), 1); blit(c, text(f"{int(g * 100)}%", 17, MUTE, "r"), x, int(174 + step * n), 1, .5)
    best = max(r["v"] for r in rows)
    for i, r in enumerate(rows):
        q = eo(seg(t, .5 + .22 * i, 1.9 + .22 * i)); y = int(176 + step * i + (step - th) / 2); top = r["v"] >= best - 1e-9; blit(c, text(r["label"], 23, INK, "s"), x0 - 18, y + th / 2, eo(seg(t, .3 + .22 * i, .9 + .22 * i)), 1, .5)
        xe = int(mix(x0, x1, r["v"] * q)); col = ACC if top else (112, 124, 142)
        if xe > x0 + 2:
            cv2.rectangle(c, (x0, y), (xe, y + th), col, -1, cv2.LINE_AA)
            if top:
                add(c, glow(60), xe, y + th / 2, .4 * q)
        ci, k = r.get("ci"), eo(seg(t, 2.0 + .22 * i, 2.6 + .22 * i))
        if ci and k > 0:
            a, b, m = int(mix(x0, x1, ci[0])), int(mix(x0, x1, ci[1])), y + th // 2; cv2.line(c, (a, m), (b, m), INK, 2, cv2.LINE_AA)
            for z in (a, b):
                cv2.line(c, (z, m - 7), (z, m + 7), INK, 2, cv2.LINE_AA)
        blit(c, text(f"{r['v'] * q * 100:.0f}%", 28, INK, "b"), 1222, y + th / 2, eo(seg(t, .8, 1.3)), 1, .5)
    blit(c, text(note, 18, MUTE, "r"), 68, 592, eo(seg(t, 2.2, 2.9)))

def s_retrieval(t, d):
    c = base(t, -80); dust(c, t, .6); r = X["ret"]; bars(c, t, "Finding the right page", r["sub"], r["rows"], r["note"]); return c

def s_qa(t, d):
    c = base(t, 80); dust(c, t, .6); r = X["qa"]; bars(c, t, "Getting the answer right", r["sub"], r["rows"], r["note"]); return c

def s_hindi(t, d):
    c = base(t); dust(c, t, .8); q = eo(t / .9 + .1); words(c, "Hindi question, English page", 66, 40, 46, t - .1)
    blit(c, panel(560, 156, 22, (247, 244, 236), 255), 66 - 60 * (1 - q), 176, q); blit(c, para(Q_HI, 29, (26, 30, 38), 500), 96 - 60 * (1 - q), 198, q)
    k = eo(seg(t, .8, 1.8)); add(c, glow(330), 960, 390, .26 * k); pr = draw_card(c, pg(HERO), mix(1500, 960, k), 392, 560, ry=mix(-60, -13 + t, k)); outline(c, pr, BOX, seg(t, 2.2, 3.2))
    for i in range(30):
        u = (t * .5 + i / 30) % 1; x, y = bez((630, 254), (720, 250), (760, 230), (930, 222), u); add(c, glow(8), x, y, k * math.sin(math.pi * u))
    hr = X.get("hi")
    if hr:
        for i, r in enumerate(hr["rows"]):
            z = eo(seg(t, 1.6 + .3 * i, 2.5 + .3 * i)); x = 66 + 290 * i; blit(c, text(f"{r['v'] * 100 * z:.0f}%", 84, ACC if r["hi"] else INK), x, 372, z); blit(c, text(r["label"], 24, MUTE, "s"), x + 4, 482, z)
        blit(c, para(hr["note"], 20, MUTE, 560), 68, 526, eo(seg(t, 2.6, 3.3)))
    return c

def s_failures(t, d):
    c = base(t, -120); dust(c, t, .5); words(c, "Where it still fails", 66, 44, 50, t - .1)
    fs = X["fails"]; step = min(150, 430 // max(1, len(fs)))
    for i, f in enumerate(fs):
        q = eo(seg(t, .6 + .9 * i, 1.4 + .9 * i)); y = 148 + step * i; cv2.line(c, (68, y), (int(mix(68, 1212, q)), y), (74, 82, 94), 2, cv2.LINE_AA)
        blit(c, para(f["title"], 28, INK, 380, "b", 3), 68, y + 16 + 16 * (1 - q), q); blit(c, para(f["text"], 23, MUTE, 720, "r", 4), 492, y + 18 + 16 * (1 - q), q)
    return c

def s_close(t, d):
    c = base(t); dust(c, t, 1.2); ks = [k for k in ("repo", "demo") if k in CARDS]
    for i, k in enumerate(ks):
        q = eo(seg(t, .1 + .25 * i, 1.4 + .25 * i)); sx = -1 if i == 0 else 1; draw_card(c, CARDS[k], mix(W / 2 + sx * 1200, W / 2 + (sx * 300 if len(ks) > 1 else 0), q), 226, 330 + 3 * t, ry=sx * -16 * q, rx=5, dim=.86)
    k = 430 if ks else 220; quadtext(c, "KhojPatram", 84, W / 2, k - 72, 1 + .04 * (1 - eo(t / 1.4)), eo(seg(t, .5, 1.1))); y = k + 106
    for i, (lab, u) in enumerate(X["links"]):
        blit(c, text(u, 25, ACC if i == 0 else INK, "s"), W / 2, y + 36 * i, eo(seg(t, 1.0 + .25 * i, 1.7 + .25 * i)), .5)
    sweep(c, (t - 1.0) / 1.5, .4); f = 1 - io(seg(t, d - .8, d - .05)); return cv2.convertScaleAbs(c, alpha=f) if f < 1 else c

SCENES = {"title": s_title, "problem": s_problem, "approach": s_approach, "shots": s_shots, "evidence": s_evidence, "retrieval": s_retrieval, "qa": s_qa, "hindi": s_hindi, "failures": s_failures, "close": s_close}
CUT = .42

def scale(img, s, blur=0):
    m = np.float32([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]]); o = cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REFLECT); return cv2.GaussianBlur(o, (0, 0), blur) if blur > .4 else o

def join(a, b, p, kind):
    q = io(p)
    if kind == "zoom":
        return cv2.addWeighted(scale(a, 1 + .7 * q, 7 * q), 1 - q, scale(b, .82 + .18 * q, 5 * (1 - q)), q, 0)
    if kind == "whip":
        o = int(q * W); s = np.hstack([a, b])[:, o:o + W]; n = int(110 * math.sin(math.pi * p)) | 1; return cv2.blur(s, (n, 1)) if n > 2 else s
    if kind == "wipe":
        xx = np.arange(W)[None, :] + (np.arange(H)[:, None] - H / 2) * .32; e = mix(-300, W + 300, q); m = np.clip((e - xx) / 60, 0, 1).astype(np.float32); g = np.exp(-((e - xx) / 34) ** 2)
        o = (a * (1 - m[..., None]) + b * m[..., None]) + g[..., None] * np.array(ACC) * .8; return np.uint8(np.clip(o, 0, 255))
    return cv2.addWeighted(a, 1 - q, b, q, 0)

def frame(t):
    sc = X["scenes"]; i = max(j for j, s in enumerate(sc) if t >= s["a"] or j == 0); s = sc[i]
    draw = lambda s: SCENES[s["key"]](t - s["a"], s["b"] - s["a"])
    if i + 1 < len(sc) and t > s["b"] - CUT:
        c = join(draw(s), draw(sc[i + 1]), (t - s["b"] + CUT) / (2 * CUT), sc[i + 1]["cut"])
    elif i and t < s["a"] + CUT:
        c = join(draw(sc[i - 1]), draw(s), (t - s["a"] + CUT) / (2 * CUT), s["cut"])
    else:
        c = draw(s)
    c = cv2.multiply(c, VIG, scale=1 / 255.0)
    if t < .8:
        c = cv2.convertScaleAbs(c, alpha=io(t / .8))
    for a, b, s in X["caps"]:
        if a <= t < b:
            tx = text(s, 27, INK, "s"); h, w = tx.shape[:2]; blit(c, panel(w + 44, 52, 14, (6, 8, 11), 205), W / 2, 652, 1, .5, .5); blit(c, tx, W / 2, 651, 1, .5, .5); break
    if X.get("mock"):
        blit(c, panel(250, 46, 10, (150, 24, 24), 240), 1010, 662); blit(c, text("MOCK DATA", 30), 1040, 662)
    return c

def render_chunk(job):
    a, b, out = job
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "1", "-g", "60", out], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(np.ascontiguousarray(frame(n / FPS)).data)
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed on " + out)
    return b - a

# ---------------------------------------------------------------- sound: everything except the voice is synthesised here
def noise(n, lo, hi, seed):
    f = np.fft.rfft(np.random.default_rng(seed).normal(0, 1, n)); fr = np.fft.rfftfreq(n, 1 / SR); f *= np.exp(-((np.log(np.maximum(fr, 1)) - math.log(math.sqrt(lo * hi))) / (math.log(hi / lo) / 2)) ** 2); x = np.fft.irfft(f, n); return x / (np.abs(x).max() + 1e-9)

def sfx(kind, seed=0):
    if kind == "whoosh":
        n = int(1.1 * SR); t = np.linspace(0, 1, n); e = np.sin(np.pi * t ** 1.4) ** 2; return (noise(n, 250, 1400, seed) * (1 - t) + noise(n, 900, 5200, seed + 1) * t) * e * .34
    if kind == "tick":
        n = int(.035 * SR); t = np.arange(n) / SR; return (np.sin(2 * np.pi * (2100 + 90 * (seed % 5)) * t) * .5 + noise(n, 1800, 7000, seed)) * np.exp(-t * 210) * .13
    if kind == "hit":
        n = int(2.2 * SR); t = np.arange(n) / SR; return (np.sin(2 * np.pi * (46 * t + 22 * (1 - np.exp(-t * 9)) / 9 * 2)) * np.exp(-t * 2.4) * .62 + noise(n, 60, 700, seed) * np.exp(-t * 13) * .28)
    n = int(1.4 * SR); t = np.arange(n) / SR; return sum(np.sin(2 * np.pi * f * t) * np.exp(-t * (3 + i)) for i, f in enumerate((880, 1318.5, 1760))) * .055  # chime

def music(n):
    t = np.arange(n) / SR; out = np.zeros((n, 2)); bar = 4.8; ch = [(110, 164.81, 220, 261.63, 329.63), (87.31, 174.61, 220, 261.63, 349.23), (130.81, 164.81, 196, 261.63, 392), (98, 146.83, 196, 246.94, 293.66)]
    for b in range(int(n / SR / bar) + 1):
        a = int(max(0, b * bar - .8) * SR); z = min(n, int((b * bar + bar + 1.2) * SR)); u = t[a:z]; m = z - a
        if m < 100:
            break
        e = np.minimum(1, np.arange(m) / (1.5 * SR)) * np.minimum(1, np.arange(m)[::-1] / (1.7 * SR))
        for i, f in enumerate(ch[b % 4]):
            for det, side in ((-.35, 0), (.35, 1)):
                w = 2 * np.pi * (f + det) * u; out[a:z, side] += (np.sin(w) + .32 * np.sin(2 * w + .7) + .1 * np.sin(3 * w)) * e * (.05 if i else .085)
        for k in range(8):  # soft plucked notes
            s = int((b * bar + k * bar / 8) * SR); l = int(1.1 * SR)
            if s + l < n:
                f = ch[b % 4][1 + (k * 3) % 4] * 2; v = np.arange(l) / SR; y = np.sin(2 * np.pi * f * v + 1.1 * np.sin(2 * np.pi * 2 * f * v) * np.exp(-v * 7)) * np.exp(-v * 4.6) * .035; pan = .5 + .32 * math.sin(k * 1.9 + b); out[s:s + l, 0] += y * (1 - pan); out[s:s + l, 1] += y * pan
    return out * np.minimum(1, t / 2.5)[:, None] * np.minimum(1, t[::-1] / 3.0)[:, None]

def mixdown(total, voices, events, path):
    n = int(total * SR); v = np.zeros(n)
    for a, x in voices:
        i = int(a * SR); m = min(len(x), n - i); v[i:i + m] += x[:m]
    env = np.convolve(np.abs(v[::480]), np.ones(28) / 28, "same"); env = np.interp(np.arange(n), np.arange(len(env)) * 480, np.clip(env / .05, 0, 1)); out = music(n) * (1 - .62 * env)[:, None] * 1.15
    for j, (a, kind, g) in enumerate(events):
        x = sfx(kind, j) * g; i = int(max(0, a) * SR); m = min(len(x), n - i)
        if m > 0:
            pan = .5 + .25 * math.sin(j * 2.1); out[i:i + m, 0] += x[:m] * (1 - pan) * 1.4; out[i:i + m, 1] += x[:m] * pan * 1.4
    out += v[:, None] * 1.0; pcm = np.int16(np.clip(out / max(1.0, np.abs(out).max() / .97), -1, 1) * 32767)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-", "-af", "loudnorm=I=-15:TP=-1.5:LRA=11", "-ar", str(SR), "-c:a", "aac", "-b:a", "160k", path], input=pcm.tobytes(), check=True)

async def speak(items, voice, rate):
    import edge_tts
    async def one(s):
        for k in range(3):
            try:
                com = edge_tts.Communicate(s, voice, rate=f"{rate:+d}%", boundary="WordBoundary"); au, wb = b"", []
                async for ch in com.stream():
                    if ch["type"] == "audio":
                        au += ch["data"]
                    elif ch["type"] == "WordBoundary":
                        wb.append((ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7))
                if au:
                    return au, wb or [(0.0, len(au) / 6000)]
            except Exception as e:
                err = e; await asyncio.sleep(.5 + k)
        raise RuntimeError(f"edge-tts failed ({err}). A 403 means the package is too old: use edge-tts 7.4.3 or newer.")
    return await asyncio.gather(*(one(s) for s in items))

def decode(mp3):
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], input=mp3, capture_output=True, check=True).stdout, np.float32); return x / (np.sqrt(np.mean(x[np.abs(x) > .01] ** 2)) + 1e-9) * .13

def captions(s, wb, at):
    """Split narration into short phrases and time them from the voice's word marks."""
    s = s.replace("Khoj Patram", "KhojPatram"); ph = []
    for part in re.findall(r"[^.:?!;]+(?:[.:?!;]+(?=\s|$)|[.:](?=\S)[^.:?!;]*)*[.:?!;]*", s):
        part = part.strip()
        if ph and len(ph[-1]) < 22 and len(ph[-1]) + len(part) < 56:
            ph[-1] += " " + part
        elif part:
            ph.append(part)
    out = []
    for part in ph:  # long phrases are cut into even pieces, so no word is left alone
        ws, k = part.split(), math.ceil(len(part) / 56); cur, goal = "", len(part) / k
        for w in ws:
            if cur and len(cur) + len(w) / 2 > goal:
                out.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        out.append(cur)
    ph = out
    tot = sum(len(p.split()) for p in ph); out, k = [], 0
    for p in ph:
        i = min(len(wb) - 1, round(k / tot * len(wb))); k += len(p.split()); j = min(len(wb) - 1, max(i, round(k / tot * len(wb)) - 1)); out.append([at + wb[i][0] - .05, at + wb[j][1] + .3, p])
    for a, b in zip(out, out[1:]):
        a[1] = min(max(a[1], b[0] - .02), b[0]) if b[0] - a[1] < .6 else a[1]
    return out

# ---------------------------------------------------------------- inputs -> plan
def load(p, default=None):
    if p and os.path.exists(p):
        with open(p, encoding="utf8") as f:
            return [json.loads(l) for l in f if l.strip()] if p.endswith("l") else json.load(f)
    return default

def pretty(s): return READERS.get(s, s.replace("_", " ").replace("+", " + "))

def shot(url, path):
    """Real screenshot of a live page; skipped when the page does not answer 200, so no error page can reach the film."""
    import urllib.request
    try:
        if urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15).status != 200:
            return False
    except OSError as e:
        print("screenshot skipped:", url, e); return False
    prof = tempfile.mkdtemp(prefix="film_chrome_")
    try:
        subprocess.run(["C:/Program Files/Google/Chrome/Application/chrome.exe", "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", f"--user-data-dir={prof}", "--window-size=1440,900", "--virtual-time-budget=9000", f"--screenshot={path}", url], timeout=40, capture_output=True)
    except subprocess.TimeoutExpired:
        return False
    finally:
        import shutil
        shutil.rmtree(prof, ignore_errors=True)
    return os.path.exists(path)

def free_mb():
    """Memory that can still be committed on Windows; the page file cannot grow when the disk is full."""
    import ctypes
    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tf", "af", "tv", "av", "ae")]
    try:
        m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return min(m.af, m.ap * 1.5) / 1e6
    except AttributeError:
        return 8000

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--results", default="results/results.json"); A("--narrative", default="results/narrative.json"); A("--readings", default="results/readings/patram_md.jsonl"); A("--answers", default="docs/data/answers.json")
    A("--out", default="docs/film.mp4"); A("--voice", default="en-IN-NeerjaExpressiveNeural"); A("--rate", type=int, default=4); A("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 3)); A("--stills", default="", help="folder: write a few frames per scene instead of the film")
    a = ap.parse_args(); t0 = time.time(); res, nar = load(a.results, {}), load(a.narrative, {}); meta = res.get("meta", {}); mock = bool(meta.get("mock"))
    if mock and os.path.abspath(a.out).lower().startswith(ROOT.lower()):
        raise SystemExit("Mock data must not be rendered into the repository.")
    say = {}
    for v in nar.get("video_script", []):
        say[v["slide"]] = (say.get(v["slide"], "") + " " + v["say"]).strip()
    x = {"mock": mock}; tmp = tempfile.mkdtemp(prefix="film_")
    # results, only as measured
    rows = [r for r in res.get("retrieval", []) if r.get("lang", "en") == "en" and r.get("r3") is not None]; groups = {}
    for r in rows:
        groups.setdefault((r.get("chunk"), r.get("retriever")), {})[r.get("reader")] = r
    if groups:
        key = ("block", "hybrid") if len(groups.get(("block", "hybrid"), {})) > 1 else max(groups, key=lambda k: len(groups[k])); g = sorted(groups[key].values(), key=lambda r: -r["r3"])[:5]; ns = g[0].get("n")
        x["ret"] = {"rows": [{"label": pretty(r["reader"]), "v": r["r3"], "ci": r.get("r3_ci")} for r in g], "sub": "An evidence page is in the top 3, by document reader", "note": f"{ns} questions with labelled evidence pages. Lines show 95% intervals. Chunks: {key[0]}, search: {key[1]}." if ns else ""}
        en, hi = {(r["reader"], r.get("chunk"), r.get("retriever")): r for r in rows}, [r for r in res.get("retrieval", []) if r.get("lang") == "hi" and r.get("r3") is not None]
        pair = next((r for want in ("patram_md", "") for r in hi if (r["reader"], r.get("chunk"), r.get("retriever")) in en and r["reader"].startswith(want) and r.get("retriever") in ("hybrid", "dense")), None)
        if pair:
            e = en[(pair["reader"], pair.get("chunk"), pair.get("retriever"))]; x["hi"] = {"rows": [{"label": "asked in English", "v": e["r3"], "hi": False}, {"label": "asked in Hindi", "v": pair["r3"], "hi": True}], "note": f"An evidence page is in the top 3. {pretty(pair['reader'])}, {pair.get('retriever')} search, {pair.get('n')} questions."}
    q = sorted([r for r in res.get("qa", []) if r.get("lang", "en") == "en" and r.get("acc") is not None], key=lambda r: -r["acc"])[:6]
    if q:
        x["qa"] = {"rows": [{"label": (r.get("label") or pretty(r["config"]))[:34], "v": r["acc"], "ci": r.get("acc_ci")} for r in q], "sub": "Benchmark score over answerable and unanswerable questions", "note": f"{q[0].get('n')} MMLongBench-Doc questions, scored by rules that follow the benchmark's script, no AI judge. Lines show 95% intervals."}
    x["fails"] = [{"title": f.get("title", ""), "text": f.get("text", "")} for f in nar.get("failures", [])][:3]
    ans = [r for r in load(a.answers, []) if r.get("correct") and r.get("found") and any(p.get("doc") == G and p.get("page") == 8 for p in r.get("pages", [])) and re.search("bankers|बैंकर", r.get("question", ""))]
    if ans:
        v = sorted(ans, key=lambda r: r.get("lang") != "hi")[0]["answer"]; x["rec"] = {"answer": ", ".join(map(str, v)) if isinstance(v, list) else re.sub(r"[\[\]'\"]", "", str(v))}
    rd = load(a.readings, []); hero = next((r["text"] for r in rd if r["doc"] == G and r["page"] == 8), None)
    if hero:
        from khoj.chunk import chunk, strip_fence
        x["md"] = [l[:66] for l in strip_fence(hero).splitlines() if l.strip()][:17]; x["chunks"] = chunk(hero, "block")[:3]
        try:
            from khoj.index import Embedder, Index
            emb = Embedder()
            if mock:
                emb.path = os.path.join(tmp, "embed.npz")  # test vectors never touch the repository
            x["top"] = [[h["doc"], h["page"]] for h in Index(rd, "block", emb).search(Q_HI, "hybrid", 3)]
        except Exception as e:
            print("live search skipped:", e)
    import pymupdf
    from khoj.corpus import pdf_path, render
    with pymupdf.open(pdf_path(G)) as d:
        x["layer"] = d[7].get_text().strip().splitlines(); assert "bankers" not in d[7].get_text().lower()
    links = nar.get("links", {}); x["links"] = [(k, re.sub(r"^https?://", "", links[k]).rstrip("/")) for k in ("repo", "demo") if links.get(k)]
    # narration
    has_check = any(re.search("verif|check", r.get("config", "") + str(r.get("label", ""))) for r in res.get("qa", [])) or not res.get("qa")
    steps = [("page", "First, every page becomes an image."), ("read", "Patram 1.5 reads that image and writes Markdown: headings, lists, tables and charts."), ("chunk", "We cut it into chunks that keep table rows under their headers, and remember the page."), ("search", "Two searches run together: one for exact words, one for meaning across languages."),
             ("top", "Their rankings are fused, and the best pages rise to the top."), ("look", "Then Patram looks again, at the page image itself."), ("check", "A second pass checks the evidence: does this page really support the answer?"), ("answer", "Only then do you get an answer with its page. If nothing supports one, it says: not found.")]
    steps = [s for s in steps if s[0] != "check" or has_check]
    d = {"title": "A pile of reports, and one question, typed in Hindi: who are this company's bankers? This is Khoj Patram. It reads the page, retrieves it, and looks again.",
         "problem": "Ordinary search reads the text stored inside a file. On this annual report page, you can see the bankers' names, but they are drawn as shapes. The file's own text is only a heading and a page number, so searching for bankers finds nothing.",
         "evidence": "Here is that page. The answer sits in one small block, and the citation takes you straight to it.", "retrieval": "We measured it on a public benchmark. This is how often each reader put a correct page in the top three.",
         "qa": "And this is how often each setup gave the right answer, or correctly said that there was none.", "hindi": "The same questions were then asked in Hindi, against the English pages.",
         "failures": "It is not perfect. " + " ".join(f["title"].rstrip(".") + "." for f in x["fails"]), "close": "The code, the evaluation script and the recorded runs are all public. Khoj Patram: read, retrieve, look again.", "shots": "This is the real run, on a GPU."}
    for k in ("retrieval", "qa", "hindi", "failures", "close"):
        d[k] = say.get(k) or d[k]
    shots = sorted(f for f in os.listdir(os.path.join(ROOT, "docs/img")) if f.startswith("shot_") and f.endswith(".png"))[:3] if os.path.isdir(os.path.join(ROOT, "docs/img")) and not mock else []
    order = [("title", ""), ("problem", "zoom"), ("approach", "wipe")] + ([("shots", "whip")] if shots else []) + [("evidence", "zoom")] + ([("retrieval", "wipe")] if "ret" in x else []) + ([("qa", "whip")] if "qa" in x else []) + [("hindi", "wipe")] + ([("failures", "wipe")] if x["fails"] else []) + [("close", "zoom")]
    items = [(k, s) for k, _ in order for s in ([z for _, z in steps] if k == "approach" else [d[k]])]
    tex = {f"{k[0][:6]}_{k[1]}": (k, 2200 if k == HERO else 860) for k in dict.fromkeys(PILE + [HERO] + [tuple(k) for k in x.get("top", [])])}
    imgdir = tmp if mock else os.path.join(ROOT, "docs/img"); os.makedirs(imgdir, exist_ok=True)
    def page_tex(kv):
        n, (k, size) = kv; p = os.path.join(tmp, n + ".png"); render(k[0], k[1], size).save(p, compress_level=1); return n, p
    with ThreadPoolExecutor(8) as ex:
        caps = {k: ex.submit(shot, links[k], os.path.join(imgdir, f"film_{k}.png")) for k in ("repo", "demo") if links.get(k)}; x["tex"] = dict(ex.map(page_tex, tex.items())); rate = a.rate
        while True:
            vo = asyncio.run(speak([s for _, s in items], a.voice, rate)); wav = list(ex.map(decode, [v[0] for v in vo])); t, sc, x["caps"], voices, ev, i = 0.0, [], [], [], [], 0
            for k, cut in order:
                st = t; lead, tail = {"title": (1.6, 1.5), "close": (.9, 2.4), "problem": (.9, 1.0), "evidence": (.9, 2.6), "retrieval": (.9, 1.3), "qa": (.9, 1.3)}.get(k, (.7, .8))
                if k == "approach":
                    t += .55; x["steps"] = []
                    for key, s in steps:
                        L = max(len(wav[i]) / SR + .4, 2.9); x["steps"].append({"key": key, "a": t - st, "b": t - st + L}); voices.append((t, wav[i])); x["caps"] += captions(s, vo[i][1], t); ev += [(t - .55, "whoosh", .5)] + ([(t + 1.0, "tick", 1.5), (t + 1.7, "tick", 1.5)] if key == "check" else []) + ([(t + .2, "chime", .8)] if key in ("top", "answer") else []); t += L; i += 1
                    x["steps"][0]["a"] = 0.0; t += .25
                else:
                    voices.append((t + lead, wav[i])); x["caps"] += captions(d[k], vo[i][1], t + lead); L = lead + len(wav[i]) / SR + tail
                    if k == "title":
                        wb = vo[i][1]; n = len(wb); x["type_at"] = 3.3; x["type_len"] = max(2.4, lead + wb[int(n * .50)][1] - 3.3); x["reveal_at"] = lead + wb[int(n * .52)][1] + .35; m = len(clusters(Q_HI)); ev += [(3.3 + j / m * x["type_len"], "tick", .8) for j in range(m)] + [(.2 + .16 * j, "whoosh", .16) for j in range(0, 12, 2)] + [(x["reveal_at"] - .7, "whoosh", .9), (x["reveal_at"], "hit", 1.0), (x["reveal_at"] + .3, "chime", 1.0)]
                    if k == "problem":
                        L = max(L, 9.5); ev += [(st + 6.6, "hit", .45)]
                    if k == "evidence":
                        L = max(L, 7.8); ev += [(st + .4, "whoosh", .7), (st + 4.0, "chime", 1.0)]
                    if k in ("retrieval", "qa"):
                        ev += [(st + .6 + .22 * j, "tick", 1.4) for j in range(len(x["ret" if k == "retrieval" else "qa"]["rows"]))] + [(st + 1.9, "hit", .5)]
                    if k == "close":
                        ev += [(st + .6, "hit", .8), (st + .9, "chime", 1.0)]
                    t += L; i += 1
                sc.append({"key": k, "a": st, "b": t, "cut": cut})
                if st:
                    ev.append((st - .55, "whoosh", .8))
            print(f"rate {rate:+d}%: {t:.1f} s, {len(sc)} scenes, ready at {time.time() - t0:.0f} s", flush=True)
            if t < 168:
                break
            if rate >= 30:
                raise SystemExit(f"Film is {t:.0f} s; shorten the narration in {a.narrative}.")
            rate += max(4, int((t / 166 - 1) * 110))
        for k, f in caps.items():
            if f.result():
                x["tex"][k] = os.path.join(imgdir, f"film_{k}.png")
        for s in shots:
            x["tex"][s] = os.path.join(ROOT, "docs/img", s)
    x["shots"] = shots; x["scenes"] = sc; cfg = os.path.join(tmp, "plan.json")
    with open(cfg, "w", encoding="utf8") as f:
        json.dump(x, f, ensure_ascii=False)
    if a.stills:
        os.makedirs(a.stills, exist_ok=True); setup(cfg)
        ts = [(s["key"], s["a"] + (s["b"] - s["a"]) * k) for s in sc for k in ((.3, .62, .93) if s["key"] == "title" else (.12, .75))] + [("ap_" + s["key"], sc[2]["a"] + mix(s["a"], s["b"], .8)) for s in x["steps"]] + [("cut", sc[j]["b"]) for j in (0, 1, 2)]
        for n, (k, z) in enumerate(ts):
            u = time.time(); Image.fromarray(frame(z)).save(os.path.join(a.stills, f"{n:02d}_{k}.jpg"), quality=88); print(k, f"{z:.1f}s {1000 * (time.time() - u):.0f}ms", flush=True)
        return
    N = int(t * FPS); step = 4 * FPS; n_work = max(1, min(a.workers, int((free_mb() - 500) / 330))); print(f"{n_work} workers, {free_mb():.0f} MB free", flush=True); jobs = [(k, min(N, k + step), os.path.join(tmp, f"v{k:06d}.mp4")) for k in range(0, N, step)]; au = os.path.join(tmp, "a.m4a")
    with ThreadPoolExecutor(1) as ex, ProcessPoolExecutor(n_work, initializer=setup, initargs=(cfg,)) as pool:
        fa = ex.submit(mixdown, t, voices, ev, au); done = sum(pool.map(render_chunk, jobs)); fa.result()
    print(f"{done} frames at {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(tmp, "list.txt"), "w") as f:
        f.writelines(f"file '{j[2].replace(os.sep, '/')}'\n" for j in jobs)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", os.path.join(tmp, "list.txt"), "-i", au, "-c", "copy", "-shortest", "-movflags", "+faststart", a.out], check=True)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True); print(f"{a.out}: {t:.1f} s of film, {os.path.getsize(a.out) / 1e6:.1f} MB, made in {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
