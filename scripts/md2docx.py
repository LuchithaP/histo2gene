"""Convert the project's Markdown docs to Word (.docx), one .docx next to each .md.

    python scripts/md2docx.py                 # all .md under docs/
    python scripts/md2docx.py docs/WORKFLOW.md

Uses the pandoc bundled with `pypandoc_binary` (pip install pypandoc_binary), so no
system install is needed. Re-run whenever a note changes; existing .docx files are overwritten.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]


def convert(md: Path) -> Path:
    out = md.with_suffix(".docx")
    pypandoc.convert_file(
        str(md), "docx", format="gfm+tex_math_dollars", outputfile=str(out),
        extra_args=["--resource-path", str(md.parent), f"--metadata=title:{md.stem.replace('_', ' ')}"]
        if not md.read_text(encoding="utf-8").lstrip().startswith("# ") else ["--resource-path", str(md.parent)],
    )
    return out


def main() -> None:
    targets = [Path(p).resolve() for p in sys.argv[1:]] or sorted((ROOT / "docs").rglob("*.md"))
    for md in targets:
        out = convert(md)
        print(f"{md.relative_to(ROOT)} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
