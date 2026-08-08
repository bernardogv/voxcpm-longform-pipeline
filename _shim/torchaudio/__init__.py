# Minimal torchaudio shim backed by soundfile + librosa.
# Reason: NVIDIA's nv-torch has a custom ABI; PyPI torchaudio wheels won't load.
# VoxCPM2's inference path never calls torchaudio (it resamples via librosa);
# only an unused v1 module does `import torchaudio` at module level. This shim
# makes that import succeed and stays functionally correct if ever invoked.
import numpy as _np, torch as _torch, soundfile as _sf

__version__ = "shim-0.1"

def load(path, *a, **k):
    data, sr = _sf.read(path, dtype="float32", always_2d=True)  # [frames, ch]
    return _torch.from_numpy(data.T.copy()), sr                  # [ch, frames], sr

def save(path, tensor, sample_rate, *a, **k):
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr.T
    _sf.write(path, arr, int(sample_rate))

def info(path, *a, **k):
    i = _sf.info(path)
    o = type("Info", (), {})()
    o.sample_rate, o.num_frames, o.num_channels = i.samplerate, int(i.frames), i.channels
    return o

class _Functional:
    @staticmethod
    def resample(waveform, orig_freq, new_freq, *a, **k):
        if int(orig_freq) == int(new_freq):
            return waveform
        import librosa
        arr = waveform.detach().cpu().numpy()
        out = librosa.resample(arr, orig_sr=int(orig_freq), target_sr=int(new_freq), axis=-1)
        return _torch.from_numpy(_np.ascontiguousarray(out)).to(waveform.dtype)

    @staticmethod
    def loudness(waveform, sample_rate, *a, **k):
        arr = waveform.detach().cpu().numpy()
        rms = float(_np.sqrt(_np.mean(arr ** 2)) + 1e-9)
        return _torch.tensor(20.0 * _np.log10(rms))

    @staticmethod
    def gain(waveform, gain_db=1.0, *a, **k):
        return waveform * (10.0 ** (float(gain_db) / 20.0))

functional = _Functional()

class transforms:
    pass
