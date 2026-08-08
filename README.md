# voxcpm-longform-pipeline

A production pipeline for **long-form cloned-voice TTS** built on [VoxCPM2](https://github.com/OpenBMB/VoxCPM), accelerated ~3× with [nano-vllm-voxcpm](https://pypi.org/project/nano-vllm-voxcpm/) and hardened for the NVIDIA DGX Spark (GB10, sm_121 Blackwell) — where nothing ships prebuilt and three separate ABI/kernel landmines stand between `pip install` and first audio.

VoxCPM caps out around a sentence per call; producing a listenable 10-minute episode is a different problem: chunking, stitching, keeping one voice stable for thousands of words, and *catching* the failure modes (loops, drift, garbled spans) without listening to every second. This repo is that layer.

## Pipeline

**Render** — `longform.py` splits a script into sentence-sized chunks, clones each against the reference voice (Ultimate Cloning: reference wav + its exact transcript), and stitches the takes. `longform_nano.py` is the same loop on the accelerated nano-vllm engine; `longform_dialogue.py` renders two-speaker scripts (`[HOST]` / `[GUEST]` line tags, per-speaker cloned voices, turn gap control); `render_batch.py` runs a whole season's worth of scripts unattended.

**QA (the part that makes it production, not a demo)** — every rendered episode goes through automated checks so you only spot-listen flagged timestamps:

- `audio_qa.py` — signal checks (clipping, long silences) + **ASR round-trip**: Whisper transcribes the render and diffs it against the source script, reporting garbled/missing regions with timestamps.
- `find_loops.py` — detects the classic TTS looping artifact by counting n-grams that the *audio* repeats more than the *script* does. Exit code 2 = repeats found, so it gates CI-style.
- `voice_consistency.py` — embeds the reference voice and sliding windows of each episode with a speaker encoder ([Resemblyzer](https://github.com/resemble-ai/Resemblyzer)), flagging any window where speaker similarity dips — catches identity drift mid-episode.
- `qa_one.py` — both checks for a single file; `qa_text.py` — text normalization so Whisper's "2026" matches a script's "twenty twenty-six".

**Fine-tuning** — `scripts/train_voxcpm_finetune.py` (drop into a VoxCPM checkout; it imports the upstream `src/`) plus dtype/LoRA/full-finetune inference smoke tests, for going beyond zero-shot cloning to a trained voice.

## The DGX Spark container (the war-story part)

`Dockerfile` builds `voxcpm-accel` — VoxCPM2 + nano-vllm + flash attention working on sm_121, which required three non-obvious moves:

1. **Base on NVIDIA's Spark vLLM image** (`nvcr.io/nvidia/vllm:25.12.post1-py3`) instead of building from scratch: it ships `torch 2.10-nv` and **flash-attn 2.7.4 prebuilt for Blackwell**. nano-vllm-voxcpm pins flash-attn without a version, so the prebuilt wheel satisfies it and pip leaves NVIDIA's core stack untouched.
2. **A torchaudio shim** (`_shim/torchaudio/`): PyPI torchaudio wheels won't load against nv-torch's custom ABI, but VoxCPM2's inference path never actually calls torchaudio — only an unused v1 module imports it at module level. The shim is a soundfile/librosa-backed stand-in that imports cleanly and stays functionally correct if ever invoked.
3. **cuDNN disabled in the scripts** (`torch.backends.cudnn.enabled = False`): Blackwell lacks a cuDNN engine for the AudioVAE's `conv_transpose1d`, so convolutions fall back to native CUDA while flash-attn keeps serving the transformer. Without this, generation aborts.

Result: same audio quality as the reference VoxCPM implementation at roughly 3× the throughput (A/B scripts `nano_clone.py` / `host_match.py` render identical text on both engines for a fair comparison; `nano_bench.py` measures RTF).

## Usage

```bash
docker build -t voxcpm-accel .

docker run --rm --gpus all --ipc=host -e HF_HUB_OFFLINE=1 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v $PWD:/work \
  voxcpm-accel:latest python /work/longform_nano.py \
    --text-file script.txt --ref host_ref.wav --out episode.wav
```

Provide your own `host_ref.wav` (a ~30s clean recording) and set the matching `REF_TRANSCRIPT` — Ultimate Cloning needs the exact transcript of the reference clip. Then QA the output:

```bash
python qa_one.py episode.wav script.txt host_ref.wav
```

**Clone only voices you have the rights and consent to clone.**

## License

MIT (pipeline scripts). VoxCPM2, nano-vllm-voxcpm, Whisper, and Resemblyzer carry their own licenses.
