"""Two-person (multi-speaker) cloned-voice dialogue renderer.

Script format: each line tagged with a speaker, e.g.
  [HOST] Welcome back to the show.
  [GUEST] Thanks for having me!
Lines without a tag continue the previous speaker. Each turn is rendered in that
speaker's cloned voice (Ultimate Cloning) and stitched in order.

Run in the voxcpm-accel container:
  docker run --rm --gpus all --ipc=host -e HF_HUB_OFFLINE=1 \
    -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/projects/voxcpm:/work \
    voxcpm-accel:latest python /work/longform_dialogue.py --text-file dialogue.txt --out ep.wav
"""
import argparse, re, time, numpy as np, soundfile as sf, torch
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000

# Each speaker: reference wav + the EXACT transcript of that wav (Ultimate Cloning).
SPEAKERS = {
    "HOST": {
        "ref": "host_ref.wav",
        "text": ("Hey, thanks for tuning in. I'm recording this on a quiet afternoon, "
                 "just talking the way I normally would. Today I want to walk through a "
                 "few ideas, some about technology, some about everyday life, and "
                 "hopefully keep things interesting. So grab a coffee, settle in, and "
                 "let's get started."),
    },
    "GUEST": {
        "ref": "guest_ref.wav",  # clean reference (sim 0.92); supersedes noisy guest_ref_raw.wav
        "text": ("Hi there. I'm recording this in a quiet room so it's nice and clear. "
                 "I'll just talk for a bit the way I normally would, about everyday things, "
                 "like coffee, weekend plans, and whatever's on my mind. Sometimes calm and "
                 "steady, sometimes a little more upbeat. Thanks for listening, and I hope "
                 "you're having a good day."),
    },
}
ALIASES = {"B": "HOST", "A": "GUEST"}

def to_samples(chunks):
    parts = [np.frombuffer(c, dtype=np.float32) if isinstance(c, (bytes, bytearray))
             else np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)

def parse_script(text):
    turns = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r'^\[([A-Za-z]+)\]\s*(.*)$', line)
        if not m:
            if turns:
                turns[-1][1] += " " + line
            continue
        spk = m.group(1).upper()
        spk = ALIASES.get(spk, spk)
        if spk not in SPEAKERS:
            raise SystemExit(f"Unknown speaker [{spk}] -- known: {list(SPEAKERS)}")
        turns.append([spk, m.group(2).strip()])
    return turns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", default="dialogue.wav")
    ap.add_argument("--gap-ms", type=int, default=320, help="silence between turns")
    args = ap.parse_args()

    turns = parse_script(open(args.text_file).read())
    print(f"{len(turns)} turns", flush=True)

    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    lat = {name: pool.encode_latents(open(cfg["ref"], "rb").read(), "wav")
           for name, cfg in SPEAKERS.items()}
    gap = np.zeros(int(SR * args.gap_ms / 1000), dtype=np.float32)

    wavs, t0 = [], time.time()
    for i, (spk, txt) in enumerate(turns, 1):
        cfg = SPEAKERS[spk]
        out = list(pool.generate(target_text=txt, prompt_latents=lat[spk],
                                 prompt_text=cfg["text"], ref_audio_latents=lat[spk], cfg_value=2.0))
        seg = to_samples(out)
        wavs.append(seg); wavs.append(gap)
        print(f"  [{i}/{len(turns)}] {spk}: {seg.size/SR:.1f}s | {txt[:46]}...", flush=True)

    full = np.concatenate(wavs)
    sf.write(args.out, full, SR)
    td, tg = len(full)/SR, time.time()-t0
    print(f"\nDONE: {td:.1f}s in {tg:.1f}s (RTF {tg/td:.2f}) -> {args.out}", flush=True)
    pool.stop()

if __name__ == "__main__":
    main()
