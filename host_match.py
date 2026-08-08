import soundfile as sf
from voxcpm import VoxCPM

# EXACT same text as the nano-vllm run, for an apples-to-apples quality A/B
TEXT = ("Hello from the DGX Spark. VoxCPM2 is now running through Nano V L L M, "
        "with flash attention, on the GB10 GPU. Let's see how much faster this is.")

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
sr = model.tts_model.sample_rate
wav = model.generate(text=TEXT, cfg_value=2.0, inference_timesteps=10)
sf.write("host_match.wav", wav, sr)
print(f"host_match.wav: {len(wav)/sr:.1f}s @ {sr}Hz", flush=True)
