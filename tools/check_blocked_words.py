#!/usr/bin/env python3
"""Pre-commit hook: refuse files that contain any word from a private, untracked list,
~/.config/turntable2mesh/blocked-words.txt (one word or phrase per line, # comments; matched
case-insensitively in file contents and paths). The list itself never enters the repo, so this
script names no words. No list: nothing to check, exit quietly."""

import sys
from pathlib import Path

LIST = Path("~/.config/turntable2mesh/blocked-words.txt").expanduser()


def main(files: list[str]) -> int:
    if not LIST.is_file():
        return 0
    words = [w.strip().lower() for w in LIST.read_text().splitlines()]
    words = [w for w in words if w and not w.startswith("#")]
    if not words:
        return 0
    bad = 0
    for name in files:
        p = Path(name)
        hits = [i for i, w in enumerate(words) if w in name.lower()]
        try:
            text = p.read_bytes().decode("utf-8", "ignore").lower()
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for i, w in enumerate(words):
                if w in line:
                    print(f"{name}:{lineno}: blocked word #{i + 1} from {LIST}")
                    bad += 1
        for i in hits:
            print(f"{name}: path contains blocked word #{i + 1} from {LIST}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
