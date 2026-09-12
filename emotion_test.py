import numpy as np, soundfile as sf, torch
torch.backends.cudnn.enabled = False
from nanovllm_voxcpm import VoxCPM

SR = 48000
REF = "my_voice2.wav"
PROMPT_TEXT = ("Hey, thanks for tuning in. I'm recording this on a quiet afternoon, "
               "just talking the way I normally would. Today I want to walk through a "
               "few ideas, some about technology, some about everyday life, and "
               "hopefully keep things interesting. So grab a coffee, settle in, and "
               "let's get started.")
LINE = "I genuinely cannot believe what just happened at the end of that game."
VARIANTS = {
    "neutral":  LINE,
    "excited":  "(excited, energetic, fast and animated)" + LINE.replace(".", "!"),
    "warm":     "(warm, calm, gentle, slower, intimate)" + LINE,
    "serious":  "(serious, thoughtful, low and measured)" + LINE,
}

def to_samples(ch):
    return np.concatenate([np.frombuffer(c, dtype=np.float32) if isinstance(c,(bytes,bytearray))
                           else np.asarray(c, dtype=np.float32).reshape(-1) for c in ch]) if ch else np.zeros(0,np.float32)

def main():
    pool = VoxCPM.from_pretrained("openbmb/VoxCPM2", inference_timesteps=10, enforce_eager=True)
    lat = pool.encode_latents(open(REF, "rb").read(), "wav")
    pool.generate(target_text="Warm up.", prompt_latents=lat, prompt_text=PROMPT_TEXT, ref_audio_latents=lat, cfg_value=2.0)
    for tag, text in VARIANTS.items():
        wav = to_samples(list(pool.generate(target_text=text, prompt_latents=lat,
                              prompt_text=PROMPT_TEXT, ref_audio_latents=lat, cfg_value=2.0)))
        sf.write(f"emotion_{tag}.wav", wav, SR)
        print(f"[{tag}] {len(wav)/SR:.1f}s -> emotion_{tag}.wav", flush=True)
    pool.stop(); print("DONE", flush=True)

if __name__ == "__main__":
    main()
