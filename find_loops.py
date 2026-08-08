"""Detect TTS loop artifacts: sentences/n-grams the AUDIO repeats more than the SCRIPT does.
Usage: python find_loops.py <episode.wav|flac> <script.txt>
Prints repeated segments with timestamps to spot-listen. Exit 0 = clean, 2 = repeats found.
"""
import sys, re
from collections import Counter
import numpy as np, soundfile as sf, librosa, whisper, torch
from qa_text import expand_digits

wavf, scriptf = sys.argv[1], sys.argv[2]
SR = 16000

a, sr = sf.read(wavf)
a = np.asarray(a, dtype=np.float32)
if a.ndim > 1: a = a.mean(1)
if sr != SR: a = librosa.resample(a, orig_sr=sr, target_sr=SR)

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = whisper.load_model("base.en", device=dev)
result = model.transcribe(a, language="en", fp16=(dev == "cuda"), verbose=False)

def norm(t): return re.sub(r"[^a-z\s]", " ", expand_digits(t).lower()).split()

ref = norm(open(scriptf).read())
hyp = norm(result["text"])

N = 8  # ponytail: 8-word window; long enough that repeats are loops, not idiom
refc = Counter(tuple(ref[i:i+N]) for i in range(len(ref) - N))
hypc = Counter(tuple(hyp[i:i+N]) for i in range(len(hyp) - N))
extra = {g: (c, refc[g]) for g, c in hypc.items() if c > max(1, refc[g])}

if not extra:
    print(f"CLEAN: no n-grams repeated in audio beyond the script ({len(hyp)} words transcribed)")
    sys.exit(0)

print(f"{len(extra)} audio-side repeated {N}-grams (audio-count vs script-count):")
seen = set()
for g, (hc, rc) in sorted(extra.items(), key=lambda x: -x[1][0]):
    phrase = " ".join(g)
    if any(phrase in s for s in seen): continue
    seen.add(phrase)
    print(f"  x{hc} in audio, x{rc} in script: \"{phrase}\"")
    for seg in result["segments"]:
        if phrase[:40] in re.sub(r"[^a-z\s]", " ", expand_digits(seg["text"]).lower()):
            m, s = divmod(int(seg["start"]), 60)
            print(f"      ~{m}m{s:02d}s: {seg['text'].strip()[:70]}")
sys.exit(2)
