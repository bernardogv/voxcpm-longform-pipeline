import time, numpy as np, soundfile as sf, torch
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000
REF = "my_voice2.wav"
# Exact transcript of the reference clip (Ultimate Cloning):
PROMPT_TEXT = ("Hey, thanks for tuning in. I'm recording this on a quiet afternoon, "
               "just talking the way I normally would. Today I want to walk through a "
               "few ideas, some about technology, some about everyday life, and "
               "hopefully keep things interesting. So grab a coffee, settle in, and "
               "let's get started.")
# Same target line as the host out_ultimate.wav, for an apples-to-apples A/B:
TARGET = ("This is my cloned voice using ultimate mode. Honestly, it's a little "
          "uncanny hearing myself read lines I never actually spoke.")

def to_samples(chunks):
    parts = []
    for c in chunks:
        if isinstance(c, (bytes, bytearray)):
            parts.append(np.frombuffer(c, dtype=np.float32))
        else:
            parts.append(np.asarray(c, dtype=np.float32).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)

def main():
    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    wav_bytes = open(REF, "rb").read()
    latents = pool.encode_latents(wav_bytes, "wav")
    print("encoded reference latents:", len(latents), "bytes", flush=True)

    def clone(text):
        return list(pool.generate(target_text=text, prompt_latents=latents,
                                  prompt_text=PROMPT_TEXT, ref_audio_latents=latents, cfg_value=2.0))

    clone("Warm up the engine.")  # warmup
    t = time.time()
    chunks = clone(TARGET)
    gen = time.time() - t
    wav = to_samples(chunks)
    dur = len(wav) / SR
    sf.write("nano_clone.wav", wav, SR)
    print(f"[nano clone] {dur:.1f}s in {gen:.1f}s RTF {gen/dur:.2f} -> nano_clone.wav", flush=True)
    pool.stop()
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
