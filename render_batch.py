"""Render multiple scripts in the owner's cloned voice, one model load for all."""
import re, time, numpy as np, soundfile as sf, torch
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000
REF = "my_voice2.wav"
REF_TRANSCRIPT = ("Hey, thanks for tuning in. I'm recording this on a quiet afternoon, "
                  "just talking the way I normally would. Today I want to walk through a "
                  "few ideas, some about technology, some about everyday life, and "
                  "hopefully keep things interesting. So grab a coffee, settle in, and "
                  "let's get started.")
JOBS = [
    ("script_datacenter.txt", "episode_datacenter.wav"),
    ("script_history.txt",    "episode_history.wav"),
    ("script_travel.txt",     "episode_travel.wav"),
]
GAP_MS = 180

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
    parts = [np.frombuffer(c, dtype=np.float32) if isinstance(c, (bytes, bytearray))
             else np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)

def main():
    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    latents = pool.encode_latents(open(REF, "rb").read(), "wav")
    gap = np.zeros(int(SR * GAP_MS / 1000), dtype=np.float32)

    for sfile, ofile in JOBS:
        sents = split_sentences(open(sfile).read())
        print(f"\n=== {sfile}: {len(sents)} chunks ===", flush=True)
        wavs, t0 = [], time.time()
        for i, s in enumerate(sents, 1):
            out = list(pool.generate(target_text=s, prompt_latents=latents,
                                     prompt_text=REF_TRANSCRIPT, ref_audio_latents=latents, cfg_value=2.0))
            wavs.append(to_samples(out)); wavs.append(gap)
            if i % 10 == 0 or i == len(sents):
                print(f"  {i}/{len(sents)}", flush=True)
        full = np.concatenate(wavs)
        sf.write(ofile, full, SR)
        td, tg = len(full)/SR, time.time()-t0
        print(f"DONE {ofile}: {td:.1f}s audio in {tg:.1f}s (RTF {tg/td:.2f})", flush=True)

    pool.stop()
    print("\nALL DONE", flush=True)

if __name__ == "__main__":
    main()
