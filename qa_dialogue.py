#!/usr/bin/env python3
"""QA for a two-host render: transcript match + per-speaker voice consistency.

qa_one.py scores one voice against one reference. A dialogue has two, so this
scores each speaker's own turns (from the --dump-turns file the renderer wrote)
against that speaker's reference, and checks the voices actually separated:
each speaker must beat the other reference by a margin, or the clone drifted.

  qa_dialogue.py <episode.wav> <script.txt> <turns.json> --ref HOST=a.wav --ref GUEST=b.wav

The script may still carry [SPEAKER] tags; they are stripped before alignment.
Exit 0 = PASS, 2 = REVIEW. Runs in the spark host venv (whisper + resemblyzer).
"""
import argparse, difflib, json, os, re, sys
from collections import Counter

import librosa, numpy as np, soundfile as sf, torch, whisper
from resemblyzer import VoiceEncoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_text import expand_digits
from showconf import strip_speaker_tags

SR = 16000
WINDOW_S = 12
MATCH_MIN, COVERAGE_MIN, SELF_MIN, MARGIN_MIN = 0.85, 0.92, 0.70, 0.05


def load16(path):
    a, sr = sf.read(path)
    a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(1)
    return (librosa.resample(a, orig_sr=sr, target_sr=SR) if sr != SR else a), sr, len(a)


def norm(t):
    return re.sub(r"[^a-z0-9\s]", " ", expand_digits(t).lower()).split()


def refs_from_args(items):
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--ref expects NAME=WAV, got {item!r}")
        name, path = item.split("=", 1)
        out[name.upper()] = path
    return out


def speaker_windows(audio, turns, speaker):
    """Concatenate one speaker's turns, then cut fixed windows for embedding."""
    parts = [audio[int(t["start"] * SR):int(t["end"] * SR)]
             for t in turns if t["speaker"] == speaker]
    x = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    w = WINDOW_S * SR
    if len(x) < w:
        return [x] if len(x) else []
    return [x[i:i + w] for i in range(0, len(x) - w + 1, w)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("script"); ap.add_argument("turns")
    ap.add_argument("--ref", action="append", required=True, metavar="NAME=WAV")
    ap.add_argument("--model", default="base.en")
    args = ap.parse_args()

    refs = refs_from_args(args.ref)
    turns = json.load(open(args.turns))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    audio, sr0, n0 = load16(args.wav)
    peak = float(np.max(np.abs(audio)))

    # --- transcript match (tags stripped; digits normalised to words) ---
    wm = whisper.load_model(args.model, device=dev)
    hyp = norm(wm.transcribe(audio, language="en", fp16=(dev == "cuda"), verbose=False)["text"])
    ref = norm(strip_speaker_tags(open(args.script).read()))
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    match = sm.ratio()
    matched = np.zeros(len(ref), bool)
    for a, b, s in sm.get_matching_blocks():
        matched[a:a + s] = True
    coverage = float(matched.mean()) if len(ref) else 0.0
    N = 8
    refc = Counter(tuple(ref[i:i + N]) for i in range(len(ref) - N))
    hypc = Counter(tuple(hyp[i:i + N]) for i in range(len(hyp) - N))
    loops = sum(1 for g, c in hypc.items() if c > max(1, refc[g]))

    # --- per-speaker voice consistency + separation ---
    enc = VoiceEncoder()
    def emb(x):
        return enc.embed_utterance(x / (np.max(np.abs(x)) + 1e-9) * 0.95)
    ref_emb = {name: emb(load16(path)[0]) for name, path in refs.items()}
    worst_self, worst_margin, lines = 1.0, 1.0, []
    for name in refs:
        wins = speaker_windows(audio, turns, name)
        if not wins:
            lines.append(f"  {name}: no turns found in {args.turns}")
            worst_self = 0.0
            continue
        embs = [emb(w) for w in wins]
        own = np.array([e @ ref_emb[name] for e in embs])
        others = {o: float(np.mean([e @ ref_emb[o] for e in embs])) for o in refs if o != name}
        margin = float(own.mean() - max(others.values())) if others else 1.0
        worst_self, worst_margin = min(worst_self, own.min()), min(worst_margin, margin)
        lines.append(f"  {name}: sounds-like-self {own.mean():.2f} (min {own.min():.2f}) "
                     f"| margin over other voice {margin:+.2f} | {len(wins)} windows")

    clip = peak >= 0.995
    ok = (match >= MATCH_MIN and coverage >= COVERAGE_MIN and worst_self >= SELF_MIN
          and worst_margin >= MARGIN_MIN and not clip and loops == 0)
    print(f"  transcript match {match*100:.0f}% | coverage {coverage*100:.0f}% | peak {peak:.2f}"
          f"{' CLIP!' if clip else ''}{f' | LOOPS {loops}' if loops else ''}")
    print("\n".join(lines))
    print(f"  QA: {'PASS' if ok else 'REVIEW'}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
