#!/usr/bin/env python3
"""Verify that BLASTPOST_USER_GUIDE.md stays synchronized with backend/BlastPost."""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
MAIN_CPP = ROOT / "backend" / "BlastPost" / "src" / "main.cpp"
TYPES_HPP = ROOT / "backend" / "BlastPost" / "include" / "blastpost" / "core" / "types.hpp"
GUIDE_MD = ROOT / "BLASTPOST_USER_GUIDE.md"

LATEX_PATTERNS = [
    r"(?<!\\)\$\$",
    r"(?<!\\)\$[^$\n]+\$",
    r"\\\(",
    r"\\\)",
    r"\\\[",
    r"\\\]",
    r"\\frac\b",
    r"\\Delta\b",
    r"\\mathcal\b",
    r"\\sum\b",
    r"\\text\b",
    r"\\times\b",
]


def extract_cli_flags(src: str) -> set[str]:
    flags: set[str] = set()
    # Match comparisons like: arg == "--voxel-size" or arg == "-v"
    for m in re.finditer(r'\barg\s*==\s*"(--?[a-zA-Z0-9][a-zA-Z0-9-]*)"', src):
        flags.add(m.group(1))
    return flags


def extract_subcommands(src: str) -> set[str]:
    subs: set[str] = set()
    for m in re.finditer(r'\bsubcmd\s*(?:==|!=)\s*"([a-zA-Z0-9_-]+)"', src):
        name = m.group(1)
        if name not in {"help", "-h", "--help"}:
            subs.add(name)
    return subs


def extract_quality_presets(src: str) -> set[str]:
    presets: set[str] = set()
    for m in re.finditer(r'\bq\s*==\s*"([a-zA-Z0-9_-]+)"', src):
        presets.add(m.group(1))
    return presets


def main() -> int:
    for path in (MAIN_CPP, TYPES_HPP, GUIDE_MD):
        if not path.exists():
            print(f"[check_blastpost_guide] ERROR: Missing file {path}", file=sys.stderr)
            return 1

    main_src = MAIN_CPP.read_text(encoding="utf-8")
    guide_text = GUIDE_MD.read_text(encoding="utf-8")

    errors: list[str] = []

    # 1. Check all CLI flags from main.cpp appear in BLASTPOST_USER_GUIDE.md
    flags = sorted(extract_cli_flags(main_src))
    for flag in flags:
        if re.search(rf"(?<![a-zA-Z0-9-]){re.escape(flag)}(?![a-zA-Z0-9-])", guide_text) is None:
            errors.append(f"Undocumented CLI flag in BLASTPOST_USER_GUIDE.md: {flag}")

    # 2. Check all subcommands appear in BLASTPOST_USER_GUIDE.md
    subcommands = sorted(extract_subcommands(main_src))
    for sub in subcommands:
        if f"`{sub}`" not in guide_text:
            errors.append(f"Undocumented subcommand in BLASTPOST_USER_GUIDE.md: {sub}")

    # 3. Check all quality presets appear in BLASTPOST_USER_GUIDE.md
    presets = sorted(extract_quality_presets(main_src))
    for preset in presets:
        if f"`{preset}`" not in guide_text:
            errors.append(f"Undocumented quality preset in BLASTPOST_USER_GUIDE.md: {preset}")

    # 4. Check zero raw LaTeX (Directive 7)
    for pat in LATEX_PATTERNS:
        m = re.search(pat, guide_text)
        if m:
            errors.append(f"Raw LaTeX pattern '{pat}' detected in BLASTPOST_USER_GUIDE.md: {m.group(0)!r}")

    if errors:
        print("[check_blastpost_guide] FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"[check_blastpost_guide] OK: {len(subcommands)} subcommands, "
        f"{len(flags)} CLI flags, {len(presets)} quality presets verified; 0 raw LaTeX violations."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
