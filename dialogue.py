"""Dialogue-script logic with no model or GPU dependency, so it is unit-testable.

A dialogue script tags each turn with a speaker:
    [HOST] Welcome back.
    [GUEST] Good to be here.
Untagged lines continue the current speaker; a blank line inside a turn is a
paragraph break (longer rest). The GPU driver (longform_dialogue.py) renders one
chunk at a time, so it needs a flat plan of (speaker, text, pause_after_ms) and,
once stitched, the time span of every turn for per-speaker QA.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

TAG = re.compile(r"^\[([A-Za-z]+)\]\s*(.*)$")


@dataclass
class Turn:
    speaker: str
    text: str


@dataclass
class Chunk:
    turn: int          # index into the turn list
    speaker: str
    text: str
    pause_ms: float    # rest after this chunk


def parse_dialogue(text: str, known: list[str] | None = None) -> list[Turn]:
    """Split a tagged script into turns. Unknown speakers raise ValueError."""
    turns: list[Turn] = []
    pending_break = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            pending_break = bool(turns)
            continue
        m = TAG.match(line)
        if m:
            spk = m.group(1).upper()
            if known is not None and spk not in known:
                raise ValueError(f"unknown speaker [{spk}] — known: {known}")
            turns.append(Turn(spk, m.group(2).strip()))
            pending_break = False
            continue
        if not turns:
            raise ValueError("script must start with a [SPEAKER] tag")
        sep = "\n\n" if pending_break else " "
        turns[-1].text = (turns[-1].text + sep + line).strip()
        pending_break = False
    return turns


def plan_chunks(turns: list[Turn], split: Callable[[str], list[tuple[str, bool]]],
                gap_ms: float, para_gap_ms: float, turn_gap_ms: float) -> list[Chunk]:
    """Flatten turns into render chunks. `split` returns [(chunk_text, ends_paragraph)]."""
    out: list[Chunk] = []
    for ti, turn in enumerate(turns):
        pieces = split(turn.text)
        for pi, (chunk_text, ends_para) in enumerate(pieces):
            last = pi == len(pieces) - 1
            pause = turn_gap_ms if last else (para_gap_ms if ends_para else gap_ms)
            out.append(Chunk(ti, turn.speaker, chunk_text, pause))
    return out


def chunk_spans(joins: list[tuple[float, float]], total_s: float) -> list[tuple[float, float]]:
    """Time span of each stitched chunk from stitch.join's pause list.

    Chunk i runs from the end of pause i-1 (or 0) to the start of pause i (or the
    end of the file). Requires that no chunk was dropped by stitch.join, which the
    driver guarantees by filtering empty chunks before joining.
    """
    spans, start = [], 0.0
    for a, b in joins:
        spans.append((start, a))
        start = b
    spans.append((start, total_s))
    return spans


def turn_spans(chunks: list[Chunk], spans: list[tuple[float, float]]) -> list[dict]:
    """Merge chunk spans back into one (speaker, start, end) per turn."""
    if len(chunks) != len(spans):
        raise ValueError(f"{len(chunks)} chunks but {len(spans)} spans")
    out: list[dict] = []
    for c, (a, b) in zip(chunks, spans):
        if out and out[-1]["turn"] == c.turn:
            out[-1]["end"] = round(b, 4)
        else:
            out.append({"turn": c.turn, "speaker": c.speaker,
                        "start": round(a, 4), "end": round(b, 4), "text": c.text[:48]})
    return out
