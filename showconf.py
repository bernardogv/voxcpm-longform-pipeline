#!/usr/bin/env python3
"""Show configuration: shows/<show>/show.conf, shared by bash and python.

The file is plain KEY="value" lines so `source` works in bash; this module is the
python side. Also owns the two dialogue-script helpers that both the linter and
the build need: speaker-tag stripping and speaker lookup.

CLI:  showconf.py strip <script.txt>     # print the script with [SPEAKER] tags removed
      showconf.py get <show.conf> KEY    # print one value
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

CONF_LINE = re.compile(
    r'^\s*([A-Z][A-Z0-9_]*)=(?:"([^"]*)"|\'([^\']*)\'|([^#\s]*))'
)
SPEAKER_TAG = re.compile(r"^\s*\[([A-Za-z]+)\]\s*", re.MULTILINE)


def load(path: str | Path) -> dict[str, str]:
    """Parse KEY="value" lines; comments and blanks are ignored."""
    conf: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = CONF_LINE.match(line)
        if m:
            key = m.group(1)
            val = next((g for g in m.groups()[1:] if g is not None), "")
            conf[key] = val
    return conf


def find_show_dir(path: str | Path) -> Path | None:
    """Walk up from a script path to the directory holding its show.conf."""
    p = Path(path).resolve()
    for parent in ([p] if p.is_dir() else []) + list(p.parents):
        if (parent / "show.conf").is_file():
            return parent
    return None


def speakers(conf: dict[str, str]) -> list[str]:
    return conf.get("SPEAKERS", "HOST").split()


def speaker_refs(conf: dict[str, str]) -> dict[str, tuple[str, str]]:
    """{NAME: (reference wav, transcript file or '')} from REF_<NAME> / REF_<NAME>_TEXT."""
    return {
        name: (conf.get(f"REF_{name}", ""), conf.get(f"REF_{name}_TEXT", ""))
        for name in speakers(conf)
    }


def strip_speaker_tags(text: str) -> str:
    """'[HOST] Hi there' -> 'Hi there'. Paragraph structure is kept."""
    return SPEAKER_TAG.sub("", text)


def tagged_speakers(text: str) -> list[str]:
    """Every speaker tag that appears in the script, upper-cased, in order of first use."""
    seen: list[str] = []
    for m in SPEAKER_TAG.finditer(text):
        name = m.group(1).upper()
        if name not in seen:
            seen.append(name)
    return seen


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "strip":
        sys.stdout.write(strip_speaker_tags(Path(argv[1]).read_text(encoding="utf-8")))
        return 0
    if len(argv) >= 3 and argv[0] == "get":
        print(load(argv[1]).get(argv[2], ""))
        return 0
    print(__doc__, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
