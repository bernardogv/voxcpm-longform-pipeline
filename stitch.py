"""Join independently-generated TTS chunks into one natural-sounding take.

The pipeline's original join was `concat(chunk, 180ms of digital silence, chunk)`.
Two problems that produces, both measured on real renders:

1. **Pauses are not the length you asked for.** Each chunk carries its own
   leading and trailing silence, so the 180 ms constant became 170-350 ms of
   actual silence, varying per join. The rhythm wanders.
2. **The voice steps in volume.** Chunks are generated independently and land at
   different levels — a median 6-8 dB jump across a sentence boundary, which is
   plainly audible.

So: trim each chunk to its speech, put every chunk at the same level, then insert
a pause you actually control, longer at paragraph breaks than between sentences.
"""
from __future__ import annotations

import numpy as np

SILENCE_DB = -45.0
ABSOLUTE_FLOOR_DB = -60.0   # below this a chunk holds no speech at all
KEEP_MS = 25.0          # a little room tone either side; a hard cut sounds clipped
FADE_MS = 8.0


def _env_db(x: np.ndarray, sr: int, step_ms: float = 5.0) -> tuple[np.ndarray, int]:
    n = max(1, int(step_ms / 1000 * sr))
    frames = np.array([np.sqrt((x[i:i + n] ** 2).mean()) for i in range(0, max(1, len(x) - n), n)])
    return 20 * np.log10(frames + 1e-9), n


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = SILENCE_DB,
                 keep_ms: float = KEEP_MS) -> np.ndarray:
    """Strip leading/trailing silence, keeping `keep_ms` of it on each side."""
    if len(x) == 0:
        return x
    db, n = _env_db(x, sr)
    peak = float(db.max()) if len(db) else -200.0
    # A chunk with nothing in it must come back empty. Using only the relative
    # threshold (peak - 35) would put digital silence's floor at -215 dB and
    # mark every frame as speech, so silence survives as a phantom chunk.
    if peak < ABSOLUTE_FLOOR_DB:
        return x[:0]
    voiced = np.where(db > min(threshold_db, peak - 35))[0]
    if len(voiced) == 0:
        return x[:0]
    keep = int(keep_ms / 1000 * sr)
    start = max(0, voiced[0] * n - keep)
    end = min(len(x), (voiced[-1] + 1) * n + keep)
    return x[start:end]


def speech_rms(x: np.ndarray, sr: int) -> float:
    """RMS over the louder half of the audio, so pauses don't drag the level down."""
    if len(x) == 0:
        return 0.0
    db, n = _env_db(x, sr)
    if len(db) == 0:
        return float(np.sqrt((x ** 2).mean()))
    loud = db >= np.percentile(db, 50)
    frames = [x[i * n:(i + 1) * n] for i, k in enumerate(loud) if k]
    frames = [f for f in frames if len(f)]
    return float(np.sqrt(np.concatenate(frames) ** 2).mean()) if frames else float(
        np.sqrt((x ** 2).mean()))


def match_levels(chunks: list[np.ndarray], sr: int) -> list[np.ndarray]:
    """Put every chunk at the median chunk's speech level."""
    levels = [speech_rms(c, sr) for c in chunks]
    usable = [l for l in levels if l > 0]
    if not usable:
        return chunks
    target = float(np.median(usable))
    out = []
    for chunk, level in zip(chunks, levels):
        out.append(chunk if level <= 0 else (chunk * (target / level)).astype(np.float32))
    return out


def _fade(x: np.ndarray, sr: int, ms: float = FADE_MS) -> np.ndarray:
    n = min(int(ms / 1000 * sr), len(x) // 2)
    if n <= 0:
        return x
    y = x.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def join(chunks: list[np.ndarray], sr: int, pauses_ms: list[float],
         fade_ms: float = FADE_MS, level_match: bool = True,
         return_joins: bool = False):
    """Concatenate chunks with an explicit pause after each (last one ignored).

    With return_joins, also returns the exact (start, end) of every inserted
    pause. Reconstructing those positions afterwards from chunk durations does
    not work — trimming changes every downstream offset — so QA needs them from
    the one place that knows.
    """
    kept = [trim_silence(c, sr) for c in chunks]
    keep = [i for i, c in enumerate(kept) if len(c)]
    if not keep:
        return np.zeros(0, dtype=np.float32)
    kept = [kept[i] for i in keep]
    pauses = [pauses_ms[i] if i < len(pauses_ms) else pauses_ms[-1] for i in keep]
    if level_match:
        kept = match_levels(kept, sr)

    pieces, joins, cursor = [], [], 0
    for i, chunk in enumerate(kept):
        faded = _fade(chunk, sr, fade_ms)
        pieces.append(faded)
        cursor += len(faded)
        if i < len(kept) - 1:
            pause = np.zeros(int(pauses[i] / 1000 * sr), dtype=np.float32)
            joins.append((cursor / sr, (cursor + len(pause)) / sr))
            pieces.append(pause)
            cursor += len(pause)
    out = np.concatenate(pieces)
    peak = float(np.abs(out).max())
    if peak > 0.95:
        out = out / peak * 0.95
    out = out.astype(np.float32)
    return (out, joins) if return_joins else out


def pause_for(text: str, sentence_ms: float, paragraph_ms: float,
              comma_ms: float | None = None) -> float:
    """How long to rest after a chunk, from how its text ends."""
    stripped = text.rstrip()
    if stripped.endswith("\n") or text.endswith("\n\n"):
        return paragraph_ms
    if stripped.endswith((",", ";", ":")) and comma_ms is not None:
        return comma_ms
    if stripped.endswith(("?", "!")):
        return sentence_ms * 1.15
    return sentence_ms
