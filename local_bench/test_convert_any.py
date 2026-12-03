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


def test_drum_staff_without_engine_clef() -> None:
    """Heal the World - Conductor prints its drum staff with an open box
    for a clef and "drumset" over the first bar, no name in the margin;
    Audiveris read no clef there and the staff came out a pitched "Part 4".
    It is drums, named from the word. West Side Story - Drums + Timpani
    prints "Percussion" over a cue on the timpani staff, which has no key
    signature either: the timpani stay pitched. Abba Gold - Conductor's
    margin-named Drumset stays drums and no other staff turns."""
    import partitura
    for piece, want in (
            ("Heal the World - Conductor",
             [("Part 1", "pitched"), ("Part 2", "pitched"), ("Part 3", "pitched"), ("Drumset", "drums")]),
            ("West Side Story - Drums + Timpani", [("TIMPANI", "pitched"), ("DRUMS", "drums")]),
            ("Abba Gold - Conductor (1)", [("Band", "pitched"), ("Drumset", "drums"), ("Perc.", "line")])):
        omrs = sorted((BENCH / "results" / "convert" / piece).glob("*.omr"))
        if not omrs:
            print(f"SKIP {piece}")
            continue
        systems, pages = partitura.read_layout(omrs[0])
        parts = partitura.number_staves(systems, pages)
        assert [(p.name, p.kind) for p in parts] == want, (piece, [(p.name, p.kind) for p in parts])
        if piece.startswith("Heal"):
            assert "percussion clef in the ink in 16 of 16" in parts[3].why, parts[3].why


def test_parts_named_at_upload_overrule_the_page() -> None:
    """The person who uploaded a score says which parts are drums and which
    are not, by the numbers the parts list gives them. That overrules every
    sign on the page. A part on two staves or a one-line staff keeps its
    kind, and a number past the last part is ignored."""
    import partitura
    piece = BENCH / "results" / "convert" / "Heal the World - Conductor"
    omrs = sorted(piece.glob("*.omr"))
    if not omrs:
        print(f"SKIP {piece.name}")
        return
    systems, pages = partitura.read_layout(omrs[0])
    kinds = [p.kind for p in partitura.number_staves(systems, pages, {4: "pitched", 3: "drums", 9: "drums"})]
    assert kinds == ["pitched", "pitched", "drums", "pitched"], kinds
    parts = partitura.number_staves(systems, pages, {3: "drums"})
    assert parts[2].why == "chosen at upload", parts[2].why
    assert partitura.forced_kinds(["x", "--drum-parts", "4,5", "--pitched-parts", "2"]) \
        == {2: "pitched", 4: "drums", 5: "drums"}


def test_every_reader_writes_one_map_entry_per_measure() -> None:
    """Each reader writes `<out>.measures.json` beside its result, one
    pixel entry per <measure> of every part, which the service turns into
    the web's bar map (app/review_map.py). A printed multi-bar rest is one
    box and as many entries as the measures it stands for (Adele - Drum
    Set prints seven)."""
    import json
    sys.path.insert(0, str(BENCH.parent))
    from app import review_map
    for work, kind in (
            (BENCH / "results/convert/Heal the World - Conductor", "score"),
            (BENCH / "results/convert/Adele - Drum Set", "drum"),
            (BENCH / "results/agents-2026-11-11/chord-owner", "chord")):
        if not work.exists():
            print(f"SKIP {work}")
            continue
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.musicxml"
            s = convert_any.convert_any(work, out, kind)
            assert s["ok"], s
            entries = json.loads(out.with_suffix(".measures.json").read_text())
            assert len(entries) == s["measures"], (work.name, len(entries), s["measures"])
            omr = convert_any.find_omr(work)
            review = review_map.build(entries, review_map.sheets(omr), out, kind)
            assert review is not None, work.name
            assert all(b["box"] for b in review["bars"]), work.name
            if kind == "score":
                # the web's own conversion of this job put bar 1 here
                assert review["bars"][0]["page"] == 1
                assert all(abs(a - b) < 0.02 for a, b in
                           zip(review["bars"][0]["box"], [0.07, 0.12, 0.34, 0.23])), \
                    review["bars"][0]
            if kind == "drum":
                rests = [b for b in review["bars"] if b["index"] and
                         b["box"] == review["bars"][b["index"] - 1]["box"]]
                assert rests, "no multirest shares its box"


if __name__ == "__main__":
    test_every_reader_writes_one_map_entry_per_measure()
    test_routing()
    test_boxed_numbers_on_a_rough_scan()
    test_drum_staff_without_engine_clef()
    test_parts_named_at_upload_overrule_the_page()
    print("ok")
