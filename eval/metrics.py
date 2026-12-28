"""Scoring. Answer rules follow MMLongBench-Doc's official eval_score.py (Apache-2.0); no LLM judge is used."""
import ast
import json
import random
import re
from math import isclose


def _lev(a, b):
    if len(a) > len(b):
        a, b = b, a
    d = range(len(a) + 1)
    for i, cb in enumerate(b):
        n = [i + 1]
        for j, ca in enumerate(a):
            n.append(d[j] if ca == cb else 1 + min(d[j], d[j + 1], n[-1]))
        d = n
    return d[-1]


def anls(gt, pred, thr=0.5):
    m = max(len(gt), len(pred))
    v = 1 - (_lev(gt, pred) / m if m else 0)
    return v if v > thr else 0.0


def clean(s):
    s = re.sub(r"\s*\([^)]*\)", "", str(s).lower().strip()).strip()
    s = re.sub(r"^['\"]|['\"]$", "", s).strip()
    return s.lstrip("$").strip().rstrip("%").strip()


def exact(s):
    return bool("https://" in s or s.endswith((".py", "ipynb")) or s.startswith("page") or re.fullmatch(r"\d+(-\d+|\s\d+)?", s)
                or "a.m." in s or "p.m." in s or re.fullmatch(r"\d{4}[-\s]\d{2}([-\s]\d{2})?", s) or re.fullmatch(r"[\w.%+-]+@[\w.-]+\.[a-z]{2,}", s))


def _num(s):
    return float(clean(s).replace(",", ""))


def _aslist(x):
    if isinstance(x, str) and x.strip().startswith("["):
        for f in (json.loads, ast.literal_eval):
            try:
                x = f(x); break
            except (ValueError, SyntaxError):
                pass
    return x if isinstance(x, list) else [x]


def score(gt, pred, kind):
    """0..1. Prediction 'Not found' is the benchmark's 'Not answerable'."""
    if pred == "Not found":
        pred = "Not answerable"
    if gt == "Not answerable" or pred == "Not answerable":
        return float(gt == pred)
    if isinstance(pred, list) and kind != "List":
        pred = ", ".join(map(str, pred))
    try:
        if kind == "Int":
            return float(int(_num(gt)) == int(_num(pred)))
        if kind == "Float":
            g, p = _num(gt), _num(pred)
            return float(any(isclose(x, p, rel_tol=0.01) for x in (g / 100, g, g * 100)))
    except ValueError:
        return 0.0
    if kind == "List":
        g, p = sorted(clean(x) for x in _aslist(gt)), sorted(clean(x) for x in _aslist(pred))
        if len(g) != len(p):
            return 0.0
        if re.fullmatch(r"-?[\d.]+", g[0]) or exact(g[0]):
            return float(g == p)
        return min(anls(a, b) for a, b in zip(g, p))
    g, p = clean(gt), clean(pred)
    return float(g == p) if exact(g) else anls(g, p)


def mean(x):
    return sum(x) / len(x) if x else None


def ci(x, n=2000, seed=0):
    """95% bootstrap interval over questions."""
    if not x:
        return None
    r = random.Random(seed)
    m = sorted(sum(r.choices(x, k=len(x))) / len(x) for _ in range(n))
    return [m[int(.025 * n)], m[int(.975 * n) - 1]]


def paired(a, b, n=5000, seed=0):
    """Mean difference a-b with a 95% paired bootstrap interval."""
    d = [x - y for x, y in zip(a, b)]
    return {"diff": mean(d), "ci": ci(d, n, seed), "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}
