"""Run: python3 -m pytest tests/test_style.py  (no GPU; the engine is stubbed)."""
import sys, types, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# longform_nano imports torch + nanovllm_voxcpm at module level; stub them.
for name in ("torch", "torch.backends", "torch.backends.cudnn", "nanovllm_voxcpm",
             "soundfile", "numpy"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["torch"].backends = sys.modules["torch.backends"]
sys.modules["torch.backends"].cudnn = sys.modules["torch.backends.cudnn"]
sys.modules["nanovllm_voxcpm"].VoxCPM = object

from style import split_style, strip_styles
from longform_nano import split_sentences, render_chunk


def test_split_style():
    assert split_style("(warm, calm) Hi there.") == ("warm, calm", "Hi there.")
    assert split_style("Hi there.") == (None, "Hi there.")
    assert strip_styles("(warm) A.\n\nB.\n(fast) C.") == "A.\n\nB.\nC."


def test_tag_reaches_every_chunk_of_its_paragraph_only():
    text = "(excited) One. Two.\n\nThree."
    got = split_sentences(text, max_chars=8)
    assert got == [("(excited)One.", False), ("(excited)Two.", True), ("Three.", True)]


def test_style_default_only_fills_untagged_paragraphs():
    got = split_sentences("(serious) A.\n\nB.", style="warm")
    assert [c for c, _ in got] == ["(serious)A.", "(warm)B."]


class FakePool:
    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        self.calls.append(kw)
        return []


def test_render_mode_follows_tag():
    pool = FakePool()
    import longform_nano
    longform_nano.to_samples = lambda chunks: chunks  # numpy is stubbed
    render_chunk(pool, "(warm)Hello.", b"lat", "ref words")
    render_chunk(pool, "Hello.", b"lat", "ref words")
    styled, plain = pool.calls
    assert "prompt_text" not in styled and styled["ref_audio_latents"] == b"lat"
    assert plain["prompt_text"] == "ref words" and plain["prompt_latents"] == b"lat"
