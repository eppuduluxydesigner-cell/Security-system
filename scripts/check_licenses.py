"""List the licence of every installed Python package and fail on GPL, AGPL or LGPL.

Usage: python scripts/check_licenses.py [--markdown]

Reads package metadata only (License-Expression, License, classifiers). It cannot
see libraries bundled inside wheels, e.g. the FFmpeg build inside
opencv-python-headless (LGPL-2.1); those are listed by hand in LICENSES.md.
"""

from __future__ import annotations

import re
import sys
from importlib import metadata

FORBIDDEN = re.compile(r"\b(A?GPL|LGPL)|GNU (Affero |Lesser )?General Public|GNU Library", re.I)
PERMISSIVE = re.compile(r"\b(MIT|BSD|Apache|PSF|Python Software Foundation|HPND|MIT-CMU|ISC|Unlicense|"
                        r"Historical Permission|zlib|Public Domain|CC0)\b", re.I)
SELF = {"sitetune"}
# Packages whose metadata gives no usable licence string; verified by hand (see LICENSES.md).
KNOWN = {"pillow": "MIT-CMU (HPND)", "onnxruntime": "MIT"}


def licence_of(dist: metadata.Distribution) -> str:
    md = dist.metadata
    parts = []
    if md.get("License-Expression"):
        parts.append(md["License-Expression"])
    lic = (md.get("License") or "").strip()
    if lic and len(lic) < 120 and lic.upper() != "UNKNOWN":
        parts.append(lic)
    elif lic and len(lic) >= 120:  # full licence text pasted into the field: take its first line
        parts.append(lic.splitlines()[0][:80])
    parts += [c.split("::")[-1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    return "; ".join(dict.fromkeys(p for p in parts if p))


def classify(name: str, lic: str) -> str:
    if name.lower() in KNOWN and not FORBIDDEN.search(lic):
        return "permissive"
    if FORBIDDEN.search(lic):
        # dual-licensed packages that offer a permissive choice are fine (e.g. "MIT OR GPL")
        if PERMISSIVE.search(lic) and re.search(r"\bOR\b|dual", lic, re.I):
            return "permissive"
        return "FORBIDDEN"
    return "permissive" if PERMISSIVE.search(lic) else "review"


def scan() -> list[tuple[str, str, str, str]]:
    rows = {}
    for d in metadata.distributions():
        name = d.metadata["Name"]
        if not name or name.lower() in SELF:
            continue
        lic = licence_of(d) or KNOWN.get(name.lower(), "")
        rows[name.lower()] = (name, d.version, lic, classify(name, lic))
    return sorted(rows.values(), key=lambda r: r[0].lower())


def main(argv: list[str]) -> int:
    rows = scan()
    if "--markdown" in argv:
        print("| Package | Version | Licence (from metadata) | Status |\n|---|---|---|---|")
        for r in rows:
            print(f"| {r[0]} | {r[1]} | {r[2] or '(none given)'} | {r[3]} |")
    else:
        for r in rows:
            print(f"{r[3]:11s} {r[0]:28s} {r[1]:14s} {r[2]}")
    bad = [r for r in rows if r[3] == "FORBIDDEN"]
    review = [r for r in rows if r[3] == "review"]
    if review:
        print(f"\nREVIEW by hand: {', '.join(r[0] for r in review)}", file=sys.stderr)
    if bad:
        print(f"\nFORBIDDEN licences: {', '.join(r[0] for r in bad)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
