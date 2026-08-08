"""Single-file QA: transcript-match (vs script) + voice-consistency (vs reference).
Usage: python qa_one.py <episode.wav> <script.txt> <reference.wav>
Prints PASS / REVIEW with any flagged timestamps. Exit 0 = PASS, 2 = REVIEW.
"""
import sys, re, difflib, numpy as np, soundfile as sf, librosa, whisper, torch
from collections import Counter
from resemblyzer import VoiceEncoder
from qa_text import expand_digits

wavf, scriptf, reff = sys.argv[1], sys.argv[2], sys.argv[3]
SR = 16000

def load16(p):
    a, sr = sf.read(p); a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1: a = a.mean(1)
    return librosa.resample(a, orig_sr=sr, target_sr=SR) if sr != SR else a, (sr, len(a))

def norm(t): return re.sub(r"[^a-z0-9\s]", " ", expand_digits(t).lower()).split()

dev = "cuda" if torch.cuda.is_available() else "cpu"
audio, (sr0, n0) = load16(wavf); dur = n0 / sr0
peak = float(np.max(np.abs(audio)))

# --- transcript match ---
wm = whisper.load_model("base.en", device=dev)
hyp = norm(wm.transcribe(audio, language="en", fp16=(dev == "cuda"), verbose=False)["text"])
ref = norm(open(scriptf).read())
match = difflib.SequenceMatcher(None, ref, hyp, autojunk=False).ratio()
sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
matched = np.zeros(len(ref), bool)
for a, b, s in sm.get_matching_blocks(): matched[a:a+s] = True
coverage = matched.mean()

# TTS loop artifacts: 8-grams the audio repeats MORE than the script does. Insertions
# barely dent match/coverage, so a stutter-loop can hide inside a 98% score without this.
N = 8
refc = Counter(tuple(ref[i:i+N]) for i in range(len(ref) - N))
hypc = Counter(tuple(hyp[i:i+N]) for i in range(len(hyp) - N))
loops = sum(1 for g, c in hypc.items() if c > max(1, refc[g]))

# --- voice consistency ---
enc = VoiceEncoder()
def emb(x): return enc.embed_utterance(x / (np.max(np.abs(x)) + 1e-9) * 0.95)
refemb, _ = load16(reff); refemb = emb(refemb)
W = 12 * SR
sims = np.array([emb(audio[i:i+W]) @ refemb for i in range(0, max(1, len(audio)-W+1), W)])

clip = peak >= 0.995
ok = match >= 0.85 and coverage >= 0.92 and sims.min() >= 0.70 and not clip and loops == 0
print(f"  transcript match {match*100:.0f}% | coverage {coverage*100:.0f}% | "
      f"sounds-like-you {sims.mean():.2f} (min {sims.min():.2f}) | peak {peak:.2f}"
      f"{' CLIP!' if clip else ''}"
      f"{f' | LOOPS {loops} (run find_loops.py for timestamps)' if loops else ''}")
print(f"  QA: {'PASS' if ok else 'REVIEW'}")
sys.exit(0 if ok else 2)
