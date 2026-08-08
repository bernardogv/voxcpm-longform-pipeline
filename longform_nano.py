"""Accelerated long-form cloned-voice synthesis (nano-vllm engine).

Splits text -> clones each sentence in your voice (Ultimate Cloning) -> stitches.
Run inside the voxcpm-accel container, e.g.:
  docker run --rm --gpus all --ipc=host -e HF_HUB_OFFLINE=1 \
    -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/projects/voxcpm:/work \
    voxcpm-accel:latest python /work/longform_nano.py \
      --text-file script_2min.txt --ref host_ref.wav --out episode_nano.wav
"""
import argparse, re, time, numpy as np, soundfile as sf, torch
# Blackwell/cuDNN lacks an engine for the AudioVAE conv_transpose1d -> native convs.
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000
# Exact transcript of host_ref.wav (Ultimate Cloning needs the matching transcript):
REF_TRANSCRIPT = ("Hey, thanks for tuning in. I'm recording this on a quiet afternoon, "
                  "just talking the way I normally would. Today I want to walk through a "
                  "few ideas, some about technology, some about everyday life, and "
                  "hopefully keep things interesting. So grab a coffee, settle in, and "
                  "let's get started.")

def split_sentences(text, max_chars=240):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, buf = [], ""
    for p in parts:
        if not p.strip():
            continue
        if len(buf) + len(p) + 1 <= max_chars:
            buf = (buf + " " + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks

def to_samples(chunks):
    parts = []
    for c in chunks:
        if isinstance(c, (bytes, bytearray)):
            parts.append(np.frombuffer(c, dtype=np.float32))
        else:
            parts.append(np.asarray(c, dtype=np.float32).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default="episode_nano.wav")
    ap.add_argument("--gap-ms", type=int, default=180)
    args = ap.parse_args()

    text = open(args.text_file).read()
    sentences = split_sentences(text)
    print(f"{len(sentences)} chunks to synthesize", flush=True)

    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    latents = pool.encode_latents(open(args.ref, "rb").read(), "wav")
    gap = np.zeros(int(SR * args.gap_ms / 1000), dtype=np.float32)

    wavs, t0 = [], time.time()
    for i, s in enumerate(sentences, 1):
        t = time.time()
        out = list(pool.generate(target_text=s, prompt_latents=latents, prompt_text=REF_TRANSCRIPT,
                                 ref_audio_latents=latents, cfg_value=2.0))
        seg = to_samples(out)
        wavs.append(seg); wavs.append(gap)
        print(f"  [{i}/{len(sentences)}] {len(seg)/SR:.1f}s in {time.time()-t:.1f}s | {s[:48]}...", flush=True)

    full = np.concatenate(wavs)
    sf.write(args.out, full, SR)
    td, tg = len(full)/SR, time.time()-t0
    print(f"\nDONE: {td:.1f}s audio in {tg:.1f}s (overall RTF {tg/td:.2f}) -> {args.out}", flush=True)
    pool.stop()

if __name__ == "__main__":
    main()
