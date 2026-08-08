import time, soundfile as sf, torch
from voxcpm import VoxCPM

t0 = time.time()
print("loading VoxCPM2...", flush=True)
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
sr = model.tts_model.sample_rate
print(f"loaded in {time.time()-t0:.1f}s  (sample_rate={sr})", flush=True)

def run(tag, text, **kw):
    t = time.time()
    wav = model.generate(text=text, cfg_value=2.0, inference_timesteps=10, **kw)
    gen = time.time() - t
    dur = len(wav) / sr
    sf.write(f"out_{tag}.wav", wav, sr)
    print(f"[{tag}] {dur:.1f}s audio in {gen:.1f}s -> RTF {gen/dur:.2f}  -> out_{tag}.wav", flush=True)
    return wav

# 1) plain TTS (steady-state, model already warmed during load)
run("tts", "Hello from the DGX Spark. VoxCPM2 is generating speech on the GB10 GPU at forty eight kilohertz.")

# 2) voice design from a text description, no reference audio
run("design", "(A warm, upbeat young woman, friendly podcast host)Welcome back to the show. Today we are testing voice design.")

print("peak VRAM:", round(torch.cuda.max_memory_allocated()/1e9, 2), "GB", flush=True)
