"""Patram 1.5 client. Default: any OpenAI-compatible vLLM server (PATRAM_URL). Fallback: Transformers in-process."""
import base64
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

MODEL = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")

READ = {
    "patram_md": "Convert this document page to Markdown. Keep the reading order, headings and lists. Write every table as a Markdown table. For each chart, write its title and a Markdown table of its labels and values. Output only the Markdown.",
    "patram_html": "Convert this document page to HTML. Keep the reading order, headings and lists. Write every table and every chart's data as an HTML table. Output only the HTML.",
    "patram_json": "Convert this document page to JSON: a list of blocks in reading order, each with \"type\" (heading, text, table or chart) and \"content\". For tables and charts, content is a list of rows and the first row holds the column names. Output only the JSON.",
}


def _data_url(img):
    b = io.BytesIO(); img.save(b, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


class Patram:
    def __init__(self, url=None, workers=32, batch=8):
        self.url, self.workers, self.batch, self.hf = url or os.environ.get("PATRAM_URL"), workers, batch, None

    def generate(self, jobs, log=True):
        """jobs: [{'prompt','images':[PIL],'max_tokens'}] -> list of strings (greedy decoding)."""
        t = time.time()
        out = self._vllm(jobs) if self.url else self._hf(jobs)
        if log:
            print(f"  {len(jobs)} calls in {time.time() - t:.0f}s", flush=True)
        return out

    def _vllm(self, jobs):
        import requests

        def one(j):
            content = [{"type": "image_url", "image_url": {"url": _data_url(i)}} for i in j["images"]] + [{"type": "text", "text": j["prompt"]}]
            body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": j["max_tokens"]}
            for k in range(3):
                try:
                    r = requests.post(self.url.rstrip("/") + "/chat/completions", json=body, timeout=300)
                    r.raise_for_status()
                    return r.json()["choices"][0]["message"]["content"] or ""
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
            self.hf = AutoModelForImageTextToText.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda").eval()
        out = []
        for j in jobs:
            msg = [{"role": "user", "content": [{"type": "image", "image": i} for i in j["images"]] + [{"type": "text", "text": j["prompt"]}]}]
            x = self.proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                y = self.hf.generate(**x, max_new_tokens=j["max_tokens"], do_sample=False)
            out.append(self.proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0])
        return out
