#!/usr/bin/env python3
"""Hands in the sheet: copies keyframes.jpg to /output/entry.png and prints its path.

Stdlib only. The video itself is made beforehand by render.py (run on our own
machine with any tools, exactly as competition.yaml allows); this program only
hands in the sheet, exactly as competition.yaml requires.
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    sheet = os.path.join(HERE, "keyframes.jpg")
    if not os.path.isfile(sheet):
        raise SystemExit("keyframes.jpg is missing next to main.py")
    out = os.path.join(
        os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
    shutil.copyfile(sheet, out)
    print(out)


if __name__ == "__main__":
    main()
