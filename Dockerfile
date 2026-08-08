# VoxCPM2 + Nano-vLLM accelerated TTS / voice-cloning for DGX Spark (GB10, sm_121).
#
# Base = NVIDIA's Spark vLLM image, which already ships the hard-to-build pieces:
#   torch 2.10-nv  +  flash-attn 2.7.4 prebuilt for Blackwell (sm_121).
# nano-vllm-voxcpm pins flash-attn with no version, so the prebuilt one satisfies it,
# and torch>=2.5 is satisfied by 2.10-nv -> pip keeps the NVIDIA core untouched.
FROM nvcr.io/nvidia/vllm:25.12.post1-py3

# Add VoxCPM (reference) + Nano-vLLM-VoxCPM (accelerated engine) on top.
RUN pip install --no-cache-dir voxcpm nano-vllm-voxcpm

# PyPI torchaudio wheels won't load against nv-torch's custom ABI. VoxCPM2's inference
# path never calls torchaudio (it resamples via librosa); only an unused v1 module does
# `import torchaudio` at module level. Replace it with a soundfile/librosa-backed shim
# that imports cleanly and stays functionally correct if ever invoked.
RUN pip uninstall -y torchaudio || true
COPY _shim/torchaudio /usr/local/lib/python3.12/dist-packages/torchaudio

# Project scripts (cuDNN is disabled inside them: Blackwell lacks an engine for the
# AudioVAE conv_transpose1d, so convs fall back to native CUDA; flash-attn stays).
WORKDIR /work
COPY longform.py nano_bench.py nano_clone.py host_match.py /work/
