"""Voice-consistency QA: does each episode keep sounding like the reference speaker?

Embeds the reference voice and successive windows of each episode with a speaker encoder
(Resemblyzer), then measures:
  - similarity-to-reference  (does it sound like YOU?)
  - internal consistency     (does the voice stay steady, or drift chunk to chunk?)
Flags any window that dips, with a timestamp, so you spot-listen only the suspect spot.
"""
import numpy as np, soundfile as sf, librosa
from resemblyzer import VoiceEncoder

SR = 16000
WIN = 12.0  # seconds per window
REF = "my_voice2.wav"
JOBS = [
    ("episode_datacenter.wav", "data-centers"),
    ("episode_history.wav",    "history"),
    ("episode_travel.wav",     "travel"),
    ("episode_worldcup.wav",   "world-cup"),
]
FLAG_REF = 0.70      # window vs reference below this => sounds off
FLAG_DRIFT = 0.80    # window vs episode-average below this => drifting

enc = VoiceEncoder()

def load16(path):
    a, sr = sf.read(path); a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return a

def emb(x):
    x = x / (np.max(np.abs(x)) + 1e-9) * 0.95
    return enc.embed_utterance(x)

def main():
    ref = emb(load16(REF))
    print(f"reference: {REF}\n", flush=True)
    for wavf, name in JOBS:
        try:
            a = load16(wavf)
        except Exception as e:
            print(f"[{name}] SKIP ({e})"); continue
        W = int(WIN * SR)
        embs, times = [], []
        for i in range(0, max(1, len(a) - W + 1), W):
            embs.append(emb(a[i:i+W])); times.append(i / SR)
        embs = np.vstack(embs)
        sims = embs @ ref                       # cosine to reference (unit-norm embeds)
        mean_emb = embs.mean(0); mean_emb /= (np.linalg.norm(mean_emb) + 1e-9)
        internal = embs @ mean_emb              # cosine to the episode's own average

        weak = [(s, internal[k], times[k]) for k, s in enumerate(sims)
                if s < FLAG_REF or internal[k] < FLAG_DRIFT]
        ok = sims.min() >= FLAG_REF and internal.min() >= FLAG_DRIFT
        print(f"=== [{name}] {'PASS' if ok else 'REVIEW'} ===")
        print(f"  similarity-to-you: mean {sims.mean():.2f}, min {sims.min():.2f}  |  "
              f"internal consistency: mean {internal.mean():.2f}, min {internal.min():.2f}  |  "
              f"{len(embs)} windows")
        for s, ic, t in sorted(weak)[:8]:
            print(f"    ~{int(t//60)}m{int(t%60):02d}s  to-you {s:.2f}  steady {ic:.2f}")
        print()

if __name__ == "__main__":
    main()
