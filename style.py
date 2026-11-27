"""Speaking-style tags for VoxCPM2 controllable cloning.

A paragraph (or a whole file, via --style) may open with a natural-language
instruction in parentheses, the syntax VoxCPM2 understands:

    (warm, calm, a little slower) So here's the thing about batteries...

Tags only work in controllable mode (reference latents, no prompt transcript);
Hi-Fi mode ignores them and reads them aloud. So the renderers switch mode per
chunk based on whether the chunk carries a tag.
"""
import re

_TAG = re.compile(r'^\s*\(([^()]+)\)\s*')


def split_style(text: str) -> tuple[str | None, str]:
    """'(warm) Hello.' -> ('warm', 'Hello.'); 'Hello.' -> (None, 'Hello.')."""
    m = _TAG.match(text)
    return (m.group(1).strip(), text[m.end():]) if m else (None, text)


def strip_styles(text: str) -> str:
    """Remove every paragraph-leading tag (for QA against the spoken words)."""
    return "\n".join(split_style(line)[1] for line in text.splitlines())
