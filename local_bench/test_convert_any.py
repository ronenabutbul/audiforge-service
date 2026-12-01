"""convert_any routes by chart type. Run: .venv-homr/bin/python test_convert_any.py
Skips a case whose input project is not on this machine."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import convert_any

BENCH = Path(__file__).resolve().parent
CASES = [
    (Path("/Users/ronenabutbul/Documents/אישי/audiforge-service/local_bench/results/"
          "agents-2026-11-11/chord-owner"), "chord", 16),
    (BENCH / "results/convert/Adele - Drum Set", "drum", 125),
]


def test_routing() -> None:
    for work, kind, bars in CASES:
        if not work.exists():
            print(f"SKIP {work}")
            continue
        with tempfile.TemporaryDirectory() as d:
            s = convert_any.convert_any(work, Path(d) / "out.musicxml")
        assert s["ok"], s
        assert s["kind"] == kind, (work.name, s["kind"])
        assert s["measures"] == bars, (work.name, s["measures"])


def test_boxed_numbers_on_a_rough_scan() -> None:
    """Aladdin - Percussion 1 prints thirteen boxed bar numbers on a
    screened scan. One reading each gave "2" for 24, "3S" for 35 and "10"
    for 104, and missed 61 and 87; settled by the order of the bars they
    all come out. Abba Gold - Drum Set (a clean scan) keeps every box it
    had."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
    import drum_ink
    for piece, want in (
            ("Aladdin - Percussion 1",
             [7, 15, 24, 35, 45, 53, 61, 69, 77, 87, 104, 112, 128]),
            ("Abba Gold - Drum Set",
             [n for n in range(5, 175, 5) if n not in (40, 150)])):
        omrs = sorted((Path(__file__).resolve().parent / "results" / "convert" / piece).glob("*.omr"))
        if not omrs:
            print(f"SKIP {piece}")
            continue
        marks = drum_ink.settle_boxed_numbers(omrs[0], drum_ink.boxed_marks(omrs[0]))
        got = sorted(int(m[3]) for m in marks if m[3].isdigit())
        assert got == want, (piece, got)


if __name__ == "__main__":
    test_routing()
    test_boxed_numbers_on_a_rough_scan()
    print("ok")
