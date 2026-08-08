import time, numpy as np, soundfile as sf
import torch
# Blackwell/cuDNN lacks an engine for the AudioVAE conv_transpose1d; fall back to
# native CUDA conv kernels. Attention still uses flash-attn, so the speedup stays.
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000
TEXT = ("Hello from the DGX Spark. VoxCPM2 is now running through Nano V L L M, "
        "with flash attention, on the GB10 GPU. Let's see how much faster this is.")

def to_samples(chunks):
    parts = []
    for c in chunks:
        if isinstance(c, (bytes, bytearray)):
            parts.append(np.frombuffer(c, dtype=np.float32))
        elif isinstance(c, np.ndarray):
            parts.append(c.astype(np.float32).reshape(-1))
        else:
            parts.append(np.asarray(c, dtype=np.float32).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)

def main():
    print("loading nano-vllm VoxCPM2 pool...", flush=True)
    t0 = time.time()
    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    print(f"pool ready in {time.time()-t0:.1f}s", flush=True)

    def synth(text):
        return list(pool.generate(target_text=text, cfg_value=2.0))

    w = synth("Warm up the engine.")
    print("chunk type:", type(w[0]).__name__, "| n chunks(warmup):", len(w), flush=True)

    t = time.time()
    chunks = synth(TEXT)
    gen = time.time() - t
    wav = to_samples(chunks)
    dur = len(wav) / SR
    sf.write("nano_out.wav", wav, SR)
    print(f"[nano single] {dur:.1f}s audio in {gen:.1f}s -> RTF {gen/dur:.2f}  ({len(chunks)} chunks) -> nano_out.wav", flush=True)
    pool.stop()
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
