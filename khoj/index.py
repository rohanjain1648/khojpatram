"""BM25 + multilingual dense search over chunks, fused by reciprocal rank, scored per page."""
import hashlib
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np

from .chunk import chunk
from .corpus import ROOT

EMBED_MODEL = "Xenova/multilingual-e5-small"
_TOK = re.compile(r"[^\W_]+", re.U)


def tokens(s):
    return _TOK.findall(s.lower())


class Embedder:
    """multilingual-e5-small, int8 ONNX, CPU. Vectors are cached on disk by text hash."""
    def __init__(self):
        self.sess, self.path = None, os.path.join(ROOT, "results", "embed_cache.npz")
        self.cache = {}
        if os.path.exists(self.path):
            with np.load(self.path) as z:
                self.cache = dict(zip(z["keys"].tolist(), z["vecs"].astype(np.float32)))

    def _load(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(hf_hub_download(EMBED_MODEL, "tokenizer.json"))
        self.tok.enable_truncation(512); self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        self.sess = ort.InferenceSession(hf_hub_download(EMBED_MODEL, "onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.sess.get_inputs()}

    def __call__(self, texts, prefix):
        keys = [hashlib.md5((prefix + t).encode()).hexdigest() for t in texts]
        todo = sorted({k: t for k, t in zip(keys, texts) if k not in self.cache}.items(), key=lambda kv: len(kv[1]))
        if todo and self.sess is None:
            self._load()
        for i in range(0, len(todo), 16):
            enc = self.tok.encode_batch([prefix + t for _, t in todo[i:i + 16]])
            ids = np.array([e.ids for e in enc], np.int64); mask = np.array([e.attention_mask for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            h = self.sess.run(None, {k: v for k, v in feed.items() if k in self.names})[0]
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            for (k, _), x in zip(todo[i:i + 16], v):
                self.cache[k] = x.astype(np.float32)
        if todo:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            np.savez_compressed(self.path, keys=np.array(list(self.cache)), vecs=np.stack(list(self.cache.values())).astype(np.float16))
        return np.stack([self.cache[k] for k in keys])


class Index:
    def __init__(self, readings, how="block", embed=None):
        """readings: [{'doc','page','text'}]"""
        self.chunks = [{"doc": r["doc"], "page": r["page"], "text": c} for r in readings for c in chunk(r["text"], how)]
        self.tf = [Counter(tokens(c["text"])) for c in self.chunks]
        self.len = np.array([sum(t.values()) for t in self.tf], float)
        self.avg = self.len.mean() if len(self.len) else 1.0
        self.df = Counter(w for t in self.tf for w in t)
        self.embed = embed
        self.vec = embed([c["text"] for c in self.chunks], "passage: ") if embed and self.chunks else None

    def _bm25(self, q, k1=1.5, b=0.75):
        n, s = len(self.chunks), np.zeros(len(self.chunks))
        for w in set(tokens(q)):
            if w in self.df:
                idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                tf = np.array([t.get(w, 0) for t in self.tf], float)
                s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.len / self.avg))
        return s

    def _pages(self, scores, doc):
        best = defaultdict(lambda: (-1e9, None))
        for s, c in zip(scores, self.chunks):
            key = (c["doc"], c["page"])
            if (doc is None or c["doc"] == doc) and s > best[key][0]:
                best[key] = (float(s), c["text"])
        return sorted(((s, k, t) for k, (s, t) in best.items()), key=lambda x: (-x[0], x[1]))

    def search(self, q, mode="hybrid", k=5, doc=None):
        """Return the top pages as [{'doc','page','score','text'}]."""
        runs = []
        if mode in ("bm25", "hybrid"):
            r = [x for x in self._pages(self._bm25(q), doc) if x[0] > 0]
            runs.append(r)
        if mode in ("dense", "hybrid"):
            runs.append(self._pages(self.vec @ self.embed([q], "query: ")[0], doc))
        fused, text = defaultdict(float), {}
        for run in runs:
            for rank, (_, key, t) in enumerate(run):
                fused[key] += 1 / (60 + rank); text.setdefault(key, t)
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [{"doc": d, "page": p, "score": s, "text": text[(d, p)]} for (d, p), s in top]
