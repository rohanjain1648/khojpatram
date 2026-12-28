"""Patram 1.5 client. Default: any OpenAI-compatible vLLM server (PATRAM_URL). Fallback: Transformers in-process."""
import base64
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

MODEL = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")

# Patram's own trained prompt templates (examples/hf_examples.py in the model repository).
READ = {
    "patram_md": "Parse this document to Markdown.",
    "patram_html": "Parse this document page to HTML code.",
    "patram_json": "Parse this document to JSON.",
}
SERVED = os.environ.get("PATRAM_SERVED", "patram")  # name given to `vllm serve --served-model-name`


def _data_url(img):
    b = io.BytesIO(); img.save(b, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


class Patram:
    def __init__(self, url=None, workers=32, batch=8):
        self.url, self.workers, self.batch, self.hf = url or os.environ.get("PATRAM_URL"), workers, batch, None

    def generate(self, jobs, log=True):
        """jobs: [{'prompt','images':[PIL],'max_tokens'}] -> list of strings (greedy decoding)."""
        t = time.time()
        pairs = self._vllm(jobs) if self.url else self._hf(jobs)
        out, self.truncated = [p[0] for p in pairs], [p[1] for p in pairs]
        if log:
            print(f"  {len(jobs)} calls in {time.time() - t:.0f}s", flush=True)
        return out

    def _vllm(self, jobs):
        import requests

        def one(j):
            content = [{"type": "image_url", "image_url": {"url": _data_url(i)}} for i in j["images"]] + [{"type": "text", "text": j["prompt"]}]
            body = {"model": SERVED, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": j["max_tokens"]}
            for k in range(3):
                try:
                    r = requests.post(self.url.rstrip("/") + "/chat/completions", json=body, timeout=300)
                    r.raise_for_status()
                    c = r.json()["choices"][0]
                    return (c["message"]["content"] or "", c.get("finish_reason") == "length")
                except requests.RequestException as e:
                    err = f"{e} {getattr(getattr(e, 'response', None), 'text', '')[:300]}"; time.sleep(1 + k)
            raise RuntimeError("Patram call failed: " + err)
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(one, jobs))

    def _hf(self, jobs):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if self.hf is None:
            self.proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
            self.hf = AutoModelForImageTextToText.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda").eval()
            self.proc.tokenizer.padding_side = "left"
            if self.proc.tokenizer.pad_token is None:
                self.proc.tokenizer.pad_token = self.proc.tokenizer.eos_token
        out, order = [None] * len(jobs), sorted(range(len(jobs)), key=lambda i: (len(jobs[i]["images"]), len(jobs[i]["prompt"])))
        for s in range(0, len(order), self.batch):
            part = [jobs[i] for i in order[s:s + self.batch]]
            text = [self.proc.tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "image"} for _ in j["images"]] + [{"type": "text", "text": j["prompt"]}]}], tokenize=False, add_generation_prompt=True) for j in part]
            images = [i for j in part for i in j["images"]]
            x = self.proc(text=text, return_tensors="pt", padding=True, **({"images": images} if images else {})).to("cuda")
            n = max(j["max_tokens"] for j in part)
            with torch.inference_mode():
                y = self.hf.generate(**x, max_new_tokens=n, do_sample=False)[:, x["input_ids"].shape[1]:]
            for i, t, ids in zip(order[s:s + self.batch], self.proc.post_process_image_text_to_text(y), y):
                out[i] = (t.strip(), len(ids) >= n and ids[-1].item() not in (self.proc.tokenizer.eos_token_id, self.proc.tokenizer.pad_token_id))
        return out
