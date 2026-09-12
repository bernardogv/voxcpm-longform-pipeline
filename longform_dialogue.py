"""Two-host cloned-voice dialogue renderer (nano-vllm engine).

Each [SPEAKER] turn is rendered in that speaker's cloned voice, sentence by
sentence, then everything is stitched with the same trimming and level matching
as the monologue renderer. Speakers come from the command line, not a table in
this file, so any show can use it:

  docker run --rm --gpus all --ipc=host -e HF_HUB_OFFLINE=1 \
    -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/projects/voxcpm:/work \
    voxcpm-accel:latest python /work/longform_dialogue.py \
      --text-file ep.txt --out ep.wav --dump-turns ep.turns.json \
      --speaker HOST=my_voice2.wav --speaker GUEST=guest.wav:guest.txt

`NAME=ref.wav[:transcript.txt]` — the transcript is the clip's exact words
(Ultimate Cloning). Omit it only for my_voice2.wav, whose transcript the
monologue renderer carries. --dump-turns writes each turn's time span so
qa_dialogue.py can score every speaker against its own reference.
"""
import argparse, json, os, sys, time, soundfile as sf, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch
from dialogue import parse_dialogue, plan_chunks, chunk_spans, turn_spans
from longform_nano import DEFAULT_REF_TRANSCRIPT, split_sentences, to_samples
# Blackwell/cuDNN lacks an engine for the AudioVAE conv_transpose1d -> native convs.
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000


def parse_speakers(items):
    """--speaker NAME=ref.wav[:transcript.txt] -> {NAME: (ref, transcript_text)}."""
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--speaker expects NAME=ref.wav[:transcript.txt], got {item!r}")
        name, spec = item.split("=", 1)
        ref, _, txt = spec.partition(":")
        if txt:
            transcript = open(txt).read().strip()
        elif os.path.basename(ref) == "my_voice2.wav":
            transcript = DEFAULT_REF_TRANSCRIPT
        else:
            raise SystemExit(f"speaker {name}: {ref} needs its transcript (NAME=ref.wav:ref.txt)")
        if not transcript:
            raise SystemExit(f"speaker {name}: empty transcript in {txt}")
        out[name.upper()] = (ref, transcript)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", default="dialogue.wav")
    ap.add_argument("--speaker", action="append", required=True, metavar="NAME=REF[:TXT]")
    ap.add_argument("--gap-ms", type=int, default=280, help="pause between sentences")
    ap.add_argument("--para-gap-ms", type=int, default=600, help="pause at a paragraph break")
    ap.add_argument("--turn-gap-ms", type=int, default=320, help="pause when the speaker changes")
    ap.add_argument("--no-level-match", action="store_true")
    ap.add_argument("--dump-turns", default=None, help="JSON file of per-turn time spans (for QA)")
    args = ap.parse_args()

    speakers = parse_speakers(args.speaker)
    turns = parse_dialogue(open(args.text_file).read(), known=list(speakers))
    chunks = plan_chunks(turns, split_sentences, args.gap_ms, args.para_gap_ms, args.turn_gap_ms)
    print(f"{len(turns)} turns, {len(chunks)} chunks, speakers {list(speakers)}", flush=True)

    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    latents = {name: pool.encode_latents(open(ref, "rb").read(), "wav")
               for name, (ref, _) in speakers.items()}

    wavs, kept, t0 = [], [], time.time()
    for i, c in enumerate(chunks, 1):
        t = time.time()
        lat, prompt = latents[c.speaker], speakers[c.speaker][1]
        out = list(pool.generate(target_text=c.text, prompt_latents=lat, prompt_text=prompt,
                                 ref_audio_latents=lat, cfg_value=2.0))
        seg = to_samples(out)
        # stitch.join drops silent chunks, which would shift every span after them —
        # drop them here instead so chunk i in `kept` is chunk i in the joins.
        if len(stitch.trim_silence(seg, SR)) == 0:
            print(f"  [{i}/{len(chunks)}] {c.speaker}: empty render, skipped | {c.text[:40]}", flush=True)
            continue
        wavs.append(seg); kept.append(c)
        print(f"  [{i}/{len(chunks)}] {c.speaker} {len(seg)/SR:.1f}s in {time.time()-t:.1f}s | {c.text[:40]}...", flush=True)

    full, joins = stitch.join(wavs, SR, [c.pause_ms for c in kept],
                              level_match=not args.no_level_match, return_joins=True)
    sf.write(args.out, full, SR)
    if args.dump_turns:
        spans = turn_spans(kept, chunk_spans(joins, len(full) / SR))
        with open(args.dump_turns, "w") as f:
            json.dump(spans, f)
    td, tg = len(full) / SR, time.time() - t0
    print(f"\nDONE: {td:.1f}s audio in {tg:.1f}s (overall RTF {tg/td:.2f}) -> {args.out}", flush=True)
    pool.stop()


if __name__ == "__main__":
    main()
