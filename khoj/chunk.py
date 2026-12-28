"""Turn a page reading (Markdown, HTML or JSON) into chunks that keep their page number."""
import html
import json
import re
from html.parser import HTMLParser


class _Blocks(HTMLParser):
    """Flatten HTML into heading / table / text blocks."""
    def __init__(self):
        super().__init__()
        self.blocks, self.buf, self.rows, self.row, self.cell, self.depth, self.head = [], [], None, None, None, 0, False

    def _flush(self):
        t = " ".join(" ".join(self.buf).split())
        if t:
            self.blocks.append(("heading" if self.head else "text", t))
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.depth == 0:
                self._flush(); self.rows = []
            self.depth += 1
        elif tag == "tr" and self.rows is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []
        elif self.rows is None and re.fullmatch(r"h[1-6]", tag):
            self._flush(); self.head = True
        elif self.rows is None and tag in ("p", "div", "li", "br", "section", "ul", "ol"):
            self._flush()

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
            if self.depth == 0:
                if self.rows:
                    self.blocks.append(("table", self.rows))
                self.rows = None
        elif tag == "tr" and self.row is not None and self.rows is not None:
            if any(self.row):
                self.rows.append(self.row)
            self.row = None
        elif tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(" ".join(" ".join(self.cell).split())); self.cell = None
        elif self.rows is None and re.fullmatch(r"h[1-6]", tag):
            self._flush(); self.head = False
        elif self.rows is None and tag in ("p", "div", "li", "section"):
            self._flush()

    def handle_data(self, data):
        (self.cell if self.cell is not None else self.buf).append(data)


def _from_json(node, path=""):
    if isinstance(node, dict):
        flat = {k: v for k, v in node.items() if not isinstance(v, (dict, list))}
        if flat:
            yield ("text", "; ".join(f"{k}: {v}" for k, v in flat.items() if v not in (None, "")))
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                yield from _from_json(v, k)
    elif isinstance(node, list):
        if node and all(isinstance(x, list) for x in node):
            yield ("table", [[str(c) for c in r] for r in node])
        else:
            for x in node:
                yield from _from_json(x, path)
    elif node not in (None, ""):
        yield ("text", f"{path}: {node}" if path else str(node))


def strip_fence(text):
    m = re.search(r"```(?:markdown|md|html|json)?\s*\n(.*?)(?:\n```|\Z)", text, re.S)
    return (m.group(1) if m else text).strip()


def blocks(text):
    """Yield (kind, content); tables are lists of rows whatever the input format was."""
    text = strip_fence(text)
    if text[:1] in "[{":
        try:
            return list(_from_json(json.loads(text)))
        except ValueError:
            pass
    if re.search(r"<(table|p|div|h[1-6]|ul|section)\b", text, re.I) and not re.search(r"^\s*\|.*\|\s*$", text, re.M):
        p = _Blocks(); p.feed(text); p.close(); p._flush()
        return p.blocks
    out, para, table = [], [], []

    def end_para():
        if para:
            out.append(("text", " ".join(para))); para.clear()

    def end_table():
        if table:
            out.append(("table", list(table))); table.clear()

    for line in text.splitlines():
        s = html.unescape(line.strip())
        if s.startswith("|") and s.count("|") > 1:
            end_para()
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
                table.append(cells)
            continue
        end_table()
        if not s:
            end_para()
        elif s.startswith("#"):
            end_para(); out.append(("heading", s.lstrip("# ").strip()))
        else:
            para.append(re.sub(r"<[^>]+>", " ", s))
    end_para(); end_table()
    return out


def _windows(words, size, overlap):
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)] if words else []


def chunk(text, how="block"):
    """how: page | fixed | block | row. 'block' keeps tables whole and repeats the header; 'row' writes each row as 'header: value'."""
    if how == "page":
        t = " ".join(strip_fence(text).split())
        return [t] if t else []
    if how == "fixed":
        return _windows(strip_fence(text).split(), 120, 30)
    out, title, buf = [], "", []

    def flush():
        words = " ".join(buf).split(); buf.clear()
        out.extend((title + "\n" if title else "") + w for w in _windows(words, 140, 20))

    for kind, c in blocks(text):
        if kind == "heading":
            flush(); title = c
        elif kind == "text":
            buf.append(c)
        else:
            flush()
            head, body = c[0], c[1:] or [c[0]]
            if how == "row":
                for r in body:
                    out.append((title + "\n" if title else "") + "; ".join(f"{h}: {v}" if h else v for h, v in zip(head + [""] * (len(r) - len(head)), r) if v))
            else:
                for i in range(0, len(body), 12):
                    out.append((title + "\n" if title else "") + "\n".join(" | ".join(r) for r in [head] + body[i:i + 12]))
    flush()
    if not out and title:
        out = [title]
    return [o for o in out if o.strip()]
