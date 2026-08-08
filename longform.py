"""Long-form cloned-voice synthesis: split text -> clone each sentence -> stitch."""
import argparse, re, time, numpy as np, soundfile as sf
from voxcpm import VoxCPM

# Transcript of the reference clip (required for Ultimate Cloning)
REF_TRANSCRIPT = ("Hey, thanks for tuning in. I'm recording this on a quiet afternoon, "
                  "just talking the way I normally would. Today I want to walk through a "
                  "few ideas, some about technology, some about everyday life, and "
                  "hopefully keep things interesting. So grab a coffee, settle in, and "
                  "let's get started.")

def split_sentences(text, max_chars=240):
    # split on sentence enders, then merge tiny fragments up to max_chars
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default="episode.wav")
    ap.add_argument("--gap-ms", type=int, default=180, help="silence between sentences")
    args = ap.parse_args()

    text = open(args.text_file).read()
    chunks = split_sentences(text)
    print(f"{len(chunks)} chunks to synthesize", flush=True)

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    sr = model.tts_model.sample_rate
    gap = np.zeros(int(sr * args.gap_ms / 1000), dtype=np.float32)

    wavs, t0 = [], time.time()
    for i, c in enumerate(chunks, 1):
        t = time.time()
        wav = model.generate(text=c, prompt_wav_path=args.ref, prompt_text=REF_TRANSCRIPT,
                             reference_wav_path=args.ref, cfg_value=2.0, inference_timesteps=10)
        wavs.append(np.asarray(wav, dtype=np.float32))
        wavs.append(gap)
        print(f"  [{i}/{len(chunks)}] {len(wav)/sr:.1f}s in {time.time()-t:.1f}s  | {c[:50]}...", flush=True)

    full = np.concatenate(wavs)
    sf.write(args.out, full, sr)
    total_dur, total_gen = len(full)/sr, time.time()-t0
    print(f"\nDONE: {total_dur:.1f}s audio in {total_gen:.1f}s (overall RTF {total_gen/total_dur:.2f}) -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
