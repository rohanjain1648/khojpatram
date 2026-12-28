"""results.json + narrative.json -> docs/demo.mp4 (1280x720, under 175 s, narrated and captioned)."""
import argparse, re, subprocess, sys, tempfile, time, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import khoj_docs as K

LIMIT, TARGET, GAP, LEAD, RATE = 175, 170, .35, .5, 24000
TTS = "edge-tts@7.4.3"  # run through uvx: older installed versions are refused by the voice service


def run(cmd, **k):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **k)
    if p.returncode: raise RuntimeError(f"{cmd[0]} failed: {p.stderr[-500:]}")
    return p


def speak(job):
    i, text, voice, tmp = job; t, mp3, wav = tmp / f"{i}.txt", tmp / f"{i}.mp3", tmp / f"{i}.wav"; t.write_text(text, encoding="utf-8")
    for attempt in range(3):
        try:
            run(["uvx", TTS, "--voice", voice, "--file", str(t), "--write-media", str(mp3)], timeout=40)
            to_wav(mp3, wav, 1); return wav
        except Exception as e:
            err = e; time.sleep(1 + attempt)
    raise SystemExit(f"narration failed for segment {i + 1}: {err}")


def to_wav(src, dst, tempo):
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", f"atempo={tempo:.4f}", "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])


def secs(p):
    with wave.open(str(p)) as w: return w.getnframes() / w.getframerate()


def captions(text, w=1140, sz=27):
    """Sentences, split again where one would need more than two lines."""
    out = []
    for s in re.split(r"(?<=[.!?।])\s+", text.strip()):
        cur = []
        for word in s.split():
            if len(K.wrap(" ".join(cur + [word]), w, sz)) > 2:
                cut = max((i + 1 for i, x in enumerate(cur) if x[-1] in ",;:" and i > len(cur) // 2), default=len(cur)); out.append(" ".join(cur[:cut])); cur = cur[cut:]
            cur.append(word)
        if cur: out.append(" ".join(cur))
    return out


def main():
    t0 = time.time(); ap = argparse.ArgumentParser(); K.std_args(ap, "docs/demo.mp4"); ap.add_argument("--voice", default="en-IN-NeerjaNeural"); a = ap.parse_args()
    R, N = K.load(a.results, a.narrative); K.guard(R, a.out, a.stamp); F = K.match_findings(N["findings"]); sh = K.shots(a.img)
    segs = [s for s in N["video_script"] if (s.get("say") or "").strip()]
    if not segs: sys.exit("ERROR: narrative.json has no video_script")
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(8) as ex:
        tmp = Path(td); wavs = list(ex.map(speak, [(i, s["say"], a.voice, tmp) for i, s in enumerate(segs)]))
        raw = sum(map(secs, wavs)); fixed = LEAD + GAP * len(segs) + .6; tempo = raw / (TARGET - fixed)
        if tempo > 1.3: sys.exit(f"ERROR: narration runs {raw + fixed:.0f} s; cut about {100 * (1 - 1.3 / tempo):.0f}% of the words to stay under {LIMIT} s")
        if tempo > 1:
            print(f"narration is {raw + fixed:.0f} s, speeding it up by {100 * (tempo - 1):.0f}%"); fast = [w.with_name("f" + w.name) for w in wavs]; list(ex.map(to_wav, wavs, fast, [tempo] * len(wavs))); wavs = fast
        base = {}

        def slide(key, shot):
            if (key, shot) not in base:
                c = K.PilC()
                if shot: K.frame(c, {"retrieval": "Finding the page", "qa": "An answer with its page", "hindi": "Asking in Hindi"}[key], 596); c.image(Image.open(sh[key]), 64, 108, K.W - 128, 486)
                else: K.SLIDES.get(key, K.s_findings)(c, R, N, 592, F)
                if a.stamp: c.para(K.W - 464, 12, 400, a.stamp + " DATA, NOT RESULTS", 18, b=True, col="#B42318", align="r")
                c.rect(0, 610, K.W, 110, K.INK); base[key, shot] = c.im
            return base[key, shot].copy()

        frames, audio, t = [], [], 0
        for i, (s, w) in enumerate(zip(segs, wavs)):
            with wave.open(str(w)) as f: pcm = f.readframes(f.getnframes())
            pre = b"\0\0" * round(RATE * LEAD) if i == 0 else b""; post = b"\0\0" * round(RATE * (GAP if i < len(segs) - 1 else .95)); audio.append(pre + pcm + post)
            caps = captions(s["say"]); dur = len(audio[-1]) / 2 / RATE; total = sum(len(c) + 8 for c in caps); done = 0
            for j, cap in enumerate(caps):
                im = slide(s.get("slide"), s.get("slide") in sh and done >= total * .45); c = K.PilC.__new__(K.PilC); c.im = im; c.d = K.ImageDraw.Draw(im); n = len(K.wrap(cap, 1140, 27))
                c.para(70, 665 - n * 27 * 1.3 / 2, 1140, cap, 27, col="#FFFFFF", lh=1.3, align="c")
                p = tmp / f"{i:02d}_{j:02d}.png"; im.save(p, compress_level=1); frames.append((p, dur * (len(cap) + 8) / total)); done += len(cap) + 8
            t += dur
        with wave.open(str(tmp / "a.wav"), "wb") as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(b"".join(audio))
        (tmp / "l.txt").write_text("".join(f"file '{p.as_posix()}'\nduration {d:.4f}\n" for p, d in frames) + f"file '{frames[-1][0].as_posix()}'\n")
        run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "l.txt"), "-i", str(tmp / "a.wav"), "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
             "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-t", f"{t:.3f}", str(a.out)])
    real = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(a.out)]).stdout)
    if real >= LIMIT: Path(a.out).unlink(); sys.exit(f"ERROR: video is {real:.0f} s, over the {LIMIT} s limit")
    print(f"wrote {a.out}: {real:.1f} s, {Path(a.out).stat().st_size / 1e6:.1f} MB, {len(frames)} frames, made in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
