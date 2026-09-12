#!/usr/bin/env python3
"""Transcript round-trip QA for one rendered file, against one script.

`audio_qa.py` iterates a hardcoded JOBS list, so passing it a path does nothing
— it silently QAs the old episodes instead and prints PASS for files you never
asked about. This takes the wav and script as arguments.

  render_qa.py --wav out.wav --script script.txt
"""
import argparse
import difflib
import re
import sys

import librosa
import numpy as np
import soundfile as sf
import whisper

SR = 16000
MATCH_GATE = 0.85
COVERAGE_GATE = 0.92


def norm(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--model", default="base.en")
    args = ap.parse_args()

    audio, sr0 = sf.read(args.wav)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    peak = float(np.max(np.abs(audio)))
    duration = len(audio) / sr0
    a16 = librosa.resample(audio, orig_sr=sr0, target_sr=SR) if sr0 != SR else audio

    model = whisper.load_model(args.model)
    heard = norm(model.transcribe(a16, fp16=False)["text"])
    want = norm(open(args.script).read())

    match = difflib.SequenceMatcher(None, want, heard).ratio()
    matched = sum(b.size for b in difflib.SequenceMatcher(None, want, heard).get_matching_blocks())
    coverage = matched / max(len(want), 1)
    clipped = int((np.abs(audio) >= 0.999).sum())

    ok = match >= MATCH_GATE and coverage >= COVERAGE_GATE and clipped == 0
    print(f"=== {args.wav} — {'PASS' if ok else 'REVIEW'} ===")
    print(f"  {int(duration // 60)}m{int(duration % 60):02d}s | peak {peak:.2f} | clipped {clipped}")
    print(f"  script {len(want)} words | heard {len(heard)} words")
    print(f"  transcript match {match * 100:.0f}% (gate {MATCH_GATE * 100:.0f}%) | "
          f"coverage {coverage * 100:.0f}% (gate {COVERAGE_GATE * 100:.0f}%)")

    if not ok or match < 0.95:
        sm = difflib.SequenceMatcher(None, want, heard)
        shown = 0
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal" or shown >= 8:
                continue
            print(f"    {tag:8s} script={' '.join(want[i1:i2])[:60]!r} "
                  f"heard={' '.join(heard[j1:j2])[:60]!r}")
            shown += 1
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
