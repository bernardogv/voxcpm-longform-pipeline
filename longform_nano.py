"""Accelerated long-form cloned-voice synthesis (nano-vllm engine).

Splits text -> clones each sentence in your voice (Ultimate Cloning) -> stitches.
Run inside the voxcpm-accel container, e.g.:
  docker run --rm --gpus all --ipc=host -e HF_HUB_OFFLINE=1 \
    -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/projects/voxcpm:/work \
    voxcpm-accel:latest python /work/longform_nano.py \
      --text-file script_2min.txt --ref my_voice2.wav --out episode_nano.wav
"""
import argparse, os, re, sys, time, numpy as np, soundfile as sf, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch
from style import split_style
# Blackwell/cuDNN lacks an engine for the AudioVAE conv_transpose1d -> native convs.
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000
# Ultimate Cloning needs the reference clip's exact transcript. Pass --ref-text
# to clone any voice; this default is the transcript of my_voice2.wav.
DEFAULT_REF_TRANSCRIPT = ("Hey, thanks for tuning in. I'm recording this on a quiet afternoon, "
                  "just talking the way I normally would. Today I want to walk through a "
                  "few ideas, some about technology, some about everyday life, and "
                  "hopefully keep things interesting. So grab a coffee, settle in, and "
                  "let's get started.")

def split_sentences(text, max_chars=240, style=None):
    """Split into chunks, remembering which ones ended a paragraph.

    Returns [(chunk_text, ends_paragraph)]. Paragraph ends earn a longer rest;
    without that every join gets the same pause and the delivery reads flat.
    A paragraph's leading "(style)" tag (or the `style` default) is re-attached
    to each of its chunks so every chunk renders with that delivery.
    """
    paragraphs = [p for p in re.split(r'\n\s*\n', text.strip()) if p.strip()]
    out = []
    for para in paragraphs:
        tag, para = split_style(para)
        tag = tag or style
        chunks = _split_one(para, max_chars)
        for i, c in enumerate(chunks):
            out.append((f"({tag})" + c if tag else c, i == len(chunks) - 1))
    return out


def render_chunk(pool, text, latents, ref_transcript, cfg_value=2.0):
    """Hi-Fi cloning by default; controllable cloning when the chunk opens with a
    (style) tag, since Hi-Fi mode ignores the tag and speaks it instead."""
    if split_style(text)[0]:
        out = pool.generate(target_text=text, ref_audio_latents=latents, cfg_value=cfg_value)
    else:
        out = pool.generate(target_text=text, prompt_latents=latents, prompt_text=ref_transcript,
                            ref_audio_latents=latents, cfg_value=cfg_value)
    return to_samples(list(out))


def _split_one(text, max_chars=240):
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
    ap.add_argument("--gap-ms", type=int, default=280,
                    help="pause between sentences (now the real silence, not an "
                         "addition to whatever silence each chunk carried)")
    ap.add_argument("--para-gap-ms", type=int, default=600,
                    help="pause at a paragraph break")
    ap.add_argument("--no-level-match", action="store_true",
                    help="skip evening out chunk levels")
    ap.add_argument("--dump-joins", default=None,
                    help="write the exact join timestamps to this JSON file (for QA)")
    ap.add_argument("--legacy-join", action="store_true",
                    help="old behaviour: raw concat with a fixed silence gap")
    ap.add_argument("--style", default=None,
                    help='default delivery for paragraphs without their own "(style)" tag, '
                         'e.g. "warm, conversational"')
    ap.add_argument("--ref-text", default=None,
                    help="file holding the reference clip's exact transcript; "
                         "defaults to the transcript of my_voice2.wav")
    args = ap.parse_args()

    ref_transcript = (open(args.ref_text).read().strip() if args.ref_text
                      else DEFAULT_REF_TRANSCRIPT)
    if not ref_transcript:
        raise SystemExit("empty reference transcript — cloning needs the clip's words")

    text = open(args.text_file).read()
    pairs = split_sentences(text, style=args.style)
    sentences = [c for c, _ in pairs]
    pauses = [args.para_gap_ms if ends_para else args.gap_ms for _, ends_para in pairs]
    print(f"{len(sentences)} chunks to synthesize", flush=True)

    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    latents = pool.encode_latents(open(args.ref, "rb").read(), "wav")
    wavs, t0 = [], time.time()
    for i, s in enumerate(sentences, 1):
        t = time.time()
        seg = render_chunk(pool, s, latents, ref_transcript)
        wavs.append(seg)
        print(f"  [{i}/{len(sentences)}] {len(seg)/SR:.1f}s in {time.time()-t:.1f}s | {s[:48]}...", flush=True)

    if args.legacy_join:
        gap = np.zeros(int(SR * args.gap_ms / 1000), dtype=np.float32)
        joined = []
        for seg in wavs:
            joined.append(seg); joined.append(gap)
        full = np.concatenate(joined[:-1])
    else:
        full, joins = stitch.join(wavs, SR, pauses, level_match=not args.no_level_match,
                                  return_joins=True)
        if args.dump_joins:
            import json
            with open(args.dump_joins, "w") as f:
                json.dump([{"start": round(a, 4), "end": round(b, 4)} for a, b in joins], f)
    sf.write(args.out, full, SR)
    td, tg = len(full)/SR, time.time()-t0
    print(f"\nDONE: {td:.1f}s audio in {tg:.1f}s (overall RTF {tg/td:.2f}) -> {args.out}", flush=True)
    pool.stop()

if __name__ == "__main__":
    main()
