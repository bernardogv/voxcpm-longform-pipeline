"""Automated audio QA for rendered episodes.

For each (wav, script): signal checks (peak/clip, long silence gaps) + ASR round-trip
(transcribe with Whisper, compare to source script via word-level alignment, flag
garbled/missing regions with approximate timestamps). Prints PASS / REVIEW per episode.
"""
import re, difflib, numpy as np, soundfile as sf, librosa, whisper, torch
from qa_text import expand_digits
from style import strip_styles

JOBS = [
    ("episode_datacenter.wav", "script_datacenter.txt", "data-centers"),
    ("episode_history.wav",    "script_history.txt",    "history"),
    ("episode_travel.wav",     "script_travel.txt",     "travel"),
    ("episode_worldcup.wav",   "script_worldcup.txt",   "world-cup"),
]
SR = 16000

def norm_words(t):
    return re.sub(r"[^a-z0-9\s]", " ", expand_digits(t).lower()).split()

def split_sentences(t):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', t.strip()) if s.strip()]

def silence_gaps(wav, sr, thr=0.02, min_sec=3.0):
    win = int(0.1*sr); n = len(wav)//win
    e = np.abs(wav[:n*win]).reshape(n, win).max(axis=1)
    quiet = e < thr; gaps = []; i = 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            d = (j-i)*win/sr
            if d >= min_sec:
                gaps.append((i*win/sr, d))
            i = j
        else:
            i += 1
    return gaps

def main():
    print("loading whisper (base.en) on GPU...", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("base.en", device=dev)
    for wavf, scriptf, name in JOBS:
        try:
            audio, sr0 = sf.read(wavf)
        except Exception as e:
            print(f"\n[{name}] SKIP ({e})"); continue
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        peak = float(np.max(np.abs(audio))); dur = len(audio)/sr0
        a16 = librosa.resample(audio, orig_sr=sr0, target_sr=SR) if sr0 != SR else audio
        gaps = silence_gaps(a16, SR)

        result = model.transcribe(a16, language="en", fp16=(dev == "cuda"), verbose=False)
        hyp = norm_words(result["text"])
        scripttext = open(scriptf).read()
        ref = norm_words(scripttext)
        overall = difflib.SequenceMatcher(None, ref, hyp, autojunk=False).ratio()

        # global word alignment -> which ref words got matched
        sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
        matched = np.zeros(len(ref), dtype=bool)
        for a, b, size in sm.get_matching_blocks():
            matched[a:a+size] = True

        # map sentences to ref-word index ranges, compute per-sentence match fraction
        sents = split_sentences(strip_styles(scripttext))
        pos = 0; weak = []; total_cov = 0; counted = 0
        for idx, s in enumerate(sents):
            sw = norm_words(s); L = len(sw)
            if L == 0:
                continue
            frac = matched[pos:pos+L].mean() if pos < len(ref) else 0.0
            pos += L
            if L >= 4:
                counted += 1; total_cov += frac
                if frac < 0.5:
                    ts = dur * (pos-L)/max(1, len(ref))
                    weak.append((frac, int(ts//60), int(ts % 60), s[:58]))
        coverage = total_cov/max(1, counted)

        clip = peak >= 0.995
        ok = overall >= 0.85 and coverage >= 0.92 and not clip and len(gaps) == 0
        print(f"\n=== [{name}] {'PASS' if ok else 'REVIEW'} ===")
        print(f"  {int(dur//60)}m{int(dur%60):02d}s | peak {peak:.2f}{' CLIPPING!' if clip else ''}"
              f" | transcript match {overall*100:.0f}% | word coverage {coverage*100:.0f}% | weak sentences {len(weak)}")
        if gaps:
            print("  long silence gaps: " + ", ".join(f"{int(t//60)}m{int(t%60):02d}s({d:.1f}s)" for t, d in gaps[:6]))
        for frac, mm, ss, txt in sorted(weak)[:8]:
            print(f"    ~{mm}m{ss:02d}s (match {frac*100:.0f}%): \"{txt}...\"")

if __name__ == "__main__":
    main()
