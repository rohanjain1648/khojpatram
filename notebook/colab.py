"""Run in Colab with: %run r/notebook/colab.py   Token -> official weights -> vLLM server -> full GPU evaluation -> download."""
import os
import subprocess
import time
import urllib.request

W = "/content"


def token():
    from google.colab import userdata
    for i in range(240):
        for name in (["HF_READ"] if i % 12 else ["HF_READ", "HF_TOKEN"]):
            try:
                t = userdata.get(name)
                req = urllib.request.Request("https://huggingface.co/bharatgenai/Patram1.5-7B/resolve/main/config.json", headers={"Authorization": "Bearer " + t})
                urllib.request.urlopen(req, timeout=15).read()
                print("token ok:", name, flush=True)
                return t
            except Exception as e:
                print(name, "not usable yet:", type(e).__name__, flush=True)
        time.sleep(5)
    raise SystemExit("No Hugging Face token with access to bharatgenai/Patram1.5-7B")


def up(url="http://localhost:8000/v1/models"):
    try:
        return urllib.request.urlopen(url, timeout=3).status == 200
    except Exception:
        return False


if not up():
    env = dict(os.environ, HF_TOKEN=token(), HF_XET_HIGH_PERFORMANCE="1")
    t = time.time()
    subprocess.run(f"hf download bharatgenai/Patram1.5-7B --local-dir {W}/Patram > {W}/dl.log 2>&1", shell=True, env=env, check=True)
    print(f"weights {time.time() - t:.0f}s", flush=True)
    while not os.path.exists(f"{W}/env.done"):
        time.sleep(2)
    print(f"environment ready {time.time() - t:.0f}s", flush=True)
    server = subprocess.Popen(f"bash {W}/r/notebook/serve.sh > {W}/serve.log 2>&1", shell=True)
    while not up():
        if server.poll() is not None:
            print(open(f"{W}/serve.log").read()[-6000:]); raise SystemExit("server stopped")
        time.sleep(3)
    print(f"server up {time.time() - t:.0f}s", flush=True)
from google.colab import files
for stage in ("core", "more", "formats"):
    p = subprocess.Popen(f"cd {W}/r && git pull -q; PATRAM_URL=http://localhost:8000/v1 {W}/v/bin/python -u eval/gpu_run.py {stage}", shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    subprocess.run(f"cd {W}/r && zip -qr {W}/khoj_{stage}.zip results", shell=True)
    files.download(f"{W}/khoj_{stage}.zip")
