"""results.json + narrative.json -> docs/deck.pptx (native text, charts, tables) and docs/deck.pdf."""
import argparse
from pathlib import Path

from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

import khoj_docs as K

PX = 9525
rgb = lambda h: RGBColor.from_string(h.lstrip("#"))


class PptC(K.Base):
    def __init__(self, slide): self.s = slide

    def rect(self, x, y, w, h, fill, r=0):
        sh = self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if r else MSO_SHAPE.RECTANGLE, *(Emu(round(v * PX)) for v in (x, y, w, h)))
        if r: sh.adjustments[0] = min(.5, r / min(w, h))
        sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill); sh.line.fill.background(); sh.shadow.inherit = False

    def line(self, x1, y1, x2, y2, col, w=1):
        ln = self.s.shapes.add_connector(1, *(Emu(round(v * PX)) for v in (x1, y1, x2, y2))); ln.line.color.rgb = rgb(col); ln.line.width = Pt(w * .75); ln._element.remove(ln._element.find(qn("p:style")))

    def _fill(self, p, text, sz, b, col):
        for ind, t in self._runs(str(text).split()):
            r = p.add_run(); r.text = t + " "; f = r.font; f.size, f.bold, f.color.rgb, f.name = Pt(sz * .75), b, rgb(col), "Nirmala UI" if ind else "Segoe UI"
            if ind:
                cs = etree.SubElement(r._r.get_or_add_rPr(), qn("a:cs")); cs.set("typeface", "Nirmala UI")
        if p.runs: p.runs[-1].text = p.runs[-1].text.rstrip()

    def para(self, x, y, w, text, sz, b=False, col=K.INK, lh=1.34, align="l"):
        h = len(K.wrap(text, w, sz, b)) * sz * lh; ex = 8  # small allowance: PowerPoint wraps a touch earlier
        tb = self.s.shapes.add_textbox(*(Emu(round(v * PX)) for v in (x - (ex if align == "r" else ex / 2 if align == "c" else 0), y, w + ex, h))); tf = tb.text_frame
        tf.word_wrap = True; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, part in enumerate(str(text).split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.line_spacing = Pt(sz * lh * .75); p.alignment = {"l": PP_ALIGN.LEFT, "r": PP_ALIGN.RIGHT, "c": PP_ALIGN.CENTER}[align]; self._fill(p, part, sz, b, col)
        return h

    def image(self, im, x, y, w, h):
        s = min(w / im.width, h / im.height); iw, ih = im.width * s, im.height * s
        self.s.shapes.add_picture(im.filename, *(Emu(round(v * PX)) for v in (x + (w - iw) / 2, y + (h - ih) / 2, iw, ih)))

    def hbars(self, x, y, w, h, rows):
        h = min(h, 62 * len(rows) + 30); full = w; w -= 62  # values get their own column, clear of the interval lines
        lw = min(max(K.width(r[0], 18, False) for r in rows) + 16, w * .46); ph = h - 28; cd = CategoryChartData(); cd.categories = [r[0] for r in rows]; cd.add_series("Share", [r[1] for r in rows])
        ch = self.s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, *(Emu(round(v * PX)) for v in (x, y, w, h)), cd).chart
        ch.has_legend = ch.has_title = False; ch.font.size = Pt(12.5); ch.font.name = "Segoe UI"; ch.font.color.rgb = rgb(K.INK)
        pl = ch.plots[0]; pl.gap_width = 90; pl.vary_by_categories = False
        ca, va = ch.category_axis, ch.value_axis
        ca.reverse_order = True; ca.format.line.color.rgb = rgb(K.LINE); ca.has_major_gridlines = False
        va.minimum_scale, va.maximum_scale, va.major_unit = 0, 1, .25; va.major_gridlines.format.line.color.rgb = rgb(K.LINE); va.format.line.fill.background()
        va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0%", False; va.tick_labels.font.size = Pt(10.5); va.tick_labels.font.color.rgb = rgb(K.MUT); va.tick_label_position = XL_TICK_LABEL_POSITION.HIGH
        se = pl.series[0]; se.format.fill.solid(); se.format.fill.fore_color.rgb = rgb(K.GREY)
        for i, (_, v, _, hl) in enumerate(rows):
            pt = se.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(K.ACC if hl else K.GREY)
        pa = ch._chartSpace.chart.plotArea; old = pa.find(qn("c:layout"))
        if old is not None: pa.remove(old)
        pa.insert(0, etree.fromstring('<c:layout xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:manualLayout><c:layoutTarget val="inner"/><c:xMode val="edge"/><c:yMode val="edge"/>'
                                      f'<c:x val="{lw / w:.4f}"/><c:y val="0"/><c:w val="{(w - lw - 20) / w:.4f}"/><c:h val="{ph / h:.4f}"/></c:manualLayout></c:layout>'))
        for i, r in enumerate(rows): self.para(x + full - 62, y + ph / len(rows) * (i + .5) - 14, 60, K.pct(r[1]), 21, b=True, lh=1.3, align="r")
        if all(r[2] and None not in r[2] for r in rows): self._err(se._element, rows)

    def _err(self, ser, rows):
        lit = lambda tag, vs: f'<c:{tag}><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(vs)}"/>' + "".join(f'<c:pt idx="{i}"><c:v>{max(0, v):.4f}</c:v></c:pt>' for i, v in enumerate(vs)) + f"</c:numLit></c:{tag}>"
        x = ('<c:errBars xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/>'
             + lit("plus", [r[2][1] - r[1] for r in rows]) + lit("minus", [r[1] - r[2][0] for r in rows]) + f'<c:spPr><a:ln w="19050"><a:solidFill><a:srgbClr val="{K.INK[1:]}"/></a:solidFill></a:ln></c:spPr></c:errBars>')
        ser.find(qn("c:cat")).addprevious(etree.fromstring(x))

    def table(self, x, y, w, head, rows, frac, sz=20, rh=40):
        hh = self.head_h(w, head, frac)
        g = self.s.shapes.add_table(len(rows) + 1, len(head), *(Emu(round(v * PX)) for v in (x, y, w, hh + rh * len(rows)))); t = g.table
        t._tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"; t.first_row = False; t.horz_banding = False
        for i, f in enumerate(frac): t.columns[i].width = Emu(round(w * f * PX))
        for ri, r in enumerate([head] + rows):
            t.rows[ri].height = Emu(round((hh if ri == 0 else rh) * PX))
            for ci, txt in enumerate(r):
                c = t.cell(ri, ci); c.margin_left, c.margin_right, c.margin_top, c.margin_bottom = 0, Emu(10 * PX), 0, Emu(6 * PX) if ri == 0 else 0
                s = 17 if ri == 0 else sz
                while s > 13 and len(K.wrap(txt, w * frac[ci] - 14, s)) * s * 1.2 > (hh if ri == 0 else rh - 2): s -= 1
                c.vertical_anchor = MSO_ANCHOR.BOTTOM if ri == 0 else MSO_ANCHOR.MIDDLE; p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT if ci else PP_ALIGN.LEFT
                p.line_spacing = .92; self._fill(p, txt, s, False, K.MUT if ri == 0 else K.INK)
                c._tc.get_or_add_tcPr().append(etree.fromstring(f'<a:lnB xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" w="{19050 if ri == 0 else 9525}"><a:solidFill><a:srgbClr val="{(K.INK if ri == 0 else K.LINE)[1:]}"/></a:solidFill></a:lnB>'))
        return y + hh + rh * len(rows)


def main():
    ap = argparse.ArgumentParser(); K.std_args(ap, "docs/deck.pptx"); a = ap.parse_args()
    R, N = K.load(a.results, a.narrative); K.guard(R, a.out, a.stamp); F = K.match_findings(N["findings"]); sh = K.shots(a.img)
    keys = [k for k in K.SLIDES if K.has_content(k, R, N, F)]
    if sh: keys.insert(keys.index("failures") if "failures" in keys else len(keys), "demo")
    from reportlab.pdfgen import canvas
    pdf = Path(a.out).with_suffix(".pdf"); cv = canvas.Canvas(str(pdf), pagesize=(K.W, K.H)); cv.setTitle(N["title"]); cv.setAuthor("")
    prs = Presentation(); prs.slide_width, prs.slide_height = Emu(K.W * PX), Emu(K.H * PX); prs.core_properties.title = N["title"]; prs.core_properties.author = ""
    for i, k in enumerate(keys, 1):
        for c in (PptC(prs.slides.add_slide(prs.slide_layouts[6])), K.PdfC(cv)):
            if k == "demo":
                K.frame(c, "What the user sees", 640); w = (K.W - 128 - 24 * (len(sh) - 1)) / len(sh)
                for j, f in enumerate(sh.values()): c.image(Image.open(f), 64 + j * (w + 24), 130, w, 500)
            else: K.SLIDES[k](c, R, N, 636, F)
            c.para(64, 672, 900, N["title"], 14, col=K.MUT); c.para(K.W - 164, 672, 100, str(i), 14, col=K.MUT, align="r")
            if a.stamp: c.para(K.W - 464, 12, 400, a.stamp + " DATA, NOT RESULTS", 18, b=True, col="#B42318", align="r")
        cv.showPage()
    prs.save(a.out); cv.save(); print(f"wrote {a.out} and {pdf}: {len(keys)} slides ({', '.join(keys)})")


if __name__ == "__main__":
    main()
