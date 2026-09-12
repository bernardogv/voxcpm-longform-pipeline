#!/usr/bin/env python3
"""Speaker-similarity matrix between rendered clips and reference voices.

`voice_consistency.py` hardcodes one reference and one job list, so it can only
QA the owner's voice. This takes any number of references and clips, and scores
every pair — which catches the failure that a single-reference check cannot: a
clone that scores well against its own reference but scores just as well against
a *different* speaker's, i.e. the voices did not actually separate.

  voice_similarity.py --ref Kev=a.wav --ref Commish=b.wav --clip Kev=out.wav ...
"""
import argparse

import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

PASS_SELF = 0.70        # project gate: sounds-like-you min
PASS_MARGIN = 0.05      # must beat the nearest other speaker by at least this


def pairs(items, flag):
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"{flag} expects NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        out[name.strip()] = path.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", action="append", required=True, metavar="NAME=WAV")
    ap.add_argument("--clip", action="append", required=True, metavar="NAME=WAV")
    ap.add_argument("--window", type=float, default=3.0)
    args = ap.parse_args()

    refs, clips = pairs(args.ref, "--ref"), pairs(args.clip, "--clip")
    enc = VoiceEncoder()

    def embed(path):
        return enc.embed_utterance(preprocess_wav(path))

    ref_emb = {n: embed(p) for n, p in refs.items()}
    names = sorted(ref_emb)

    print("similarity of each clip to each reference voice\n")
    print("clip".ljust(16) + "".join(n.ljust(12) for n in names) + "verdict")
    failures = 0
    for clip_name, path in clips.items():
        vec = embed(path)
        sims = {n: float(vec @ ref_emb[n]) for n in names}
        own = sims.get(clip_name)
        row = clip_name.ljust(16) + "".join(f"{sims[n]:<12.3f}" for n in names)
        if own is None:
            print(row + "(no matching reference)")
            continue
        rival = max((s for n, s in sims.items() if n != clip_name), default=0.0)
        ok = own >= PASS_SELF and (own - rival) >= PASS_MARGIN
        failures += not ok
        print(row + f"{'PASS' if ok else 'REVIEW'}  (self {own:.3f}, "
                    f"next {rival:.3f}, margin {own - rival:+.3f})")
    print(f"\ngate: self >= {PASS_SELF}, margin >= {PASS_MARGIN}")
    raise SystemExit(2 if failures else 0)


if __name__ == "__main__":
    main()
