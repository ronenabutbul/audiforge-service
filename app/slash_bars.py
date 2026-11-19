"""Beat slashes read from the page ink and written into a melodic score.

A comping part (a piano or guitar part with chord names over it) prints
bars of rhythm slashes: one slash head per beat on the staff, the player
comping from the names above. Audiveris reads none of them, so those bars
come out of the engines empty on that staff.

The slash strokes are found by `read_slashes`, the finder the chord-chart
reader (`local_bench/chord_chart.py`) imports from here: a stroke in the
staff that holds a long line rising to the right, from the second line
to the fourth.

Which bars get slashes is a rule of notation, and when the page is not
clear nothing is written:

  - a bar of beat slashes holds one plain slash per beat of its meter
    (four in 4/4) on the staff, and nothing else there: no stem on any
    slash (a stemmed slash is a written rhythm, with its own lengths,
    and a bar of them is left as the engines read it), no open slash,
    no head or rest Audiveris found on that staff;
  - the score's bar has nothing played on that staff. Slashes never
    replace notes that were read; a rest the engines wrote where the
    page shows none (the filler of an empty voice) gives way;
  - the bar of the score is found by its printed number, and the page's
    numbers may run a bar or two off the score's (an engine added or
    lost a bar earlier): the shift taken is the one under which the most
    slash bars of the page land on bars with that staff empty.

Each slash is written as the SyncSheets editor and the chord-chart
reader write one: a quarter on the middle line with <notehead>slash
</notehead> and no stem.

    slash_bars.py <work dir with .omr> <score.musicxml> [-v]
"""
from __future__ import annotations

import io
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

try:
    from app.chord_names import System
except ImportError:  # local_bench puts app/ itself on sys.path
    from chord_names import System

# The page's printed numbers may run this many bars off the score's.
MAX_SHIFT = 4
# The middle line of each clef: where a slash head sits.
MIDDLE_LINE = {"G": ("B", 4), "F": ("D", 3), "C": ("C", 4)}


def read_slashes(system: System, blocked: list[tuple[float, float]]) -> list[dict]:
    """Every slash of one staff: {x, x1, cx, top, foot, open}. `x` is
    where its foot starts, at the left. An open slash (two strokes side by
    side) lasts a half bar when narrow and a whole one when wide."""
    il = system.il
    row0 = int(1.6 * il)
    band = system.band(-row0, 5.6 * il).astype(np.uint8)
    n = max(int(1.5 * il / 1.414), 5)
    kernel = np.eye(n, dtype=np.uint8)[::-1].copy()        # rising to the right
    opened = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)
    count, _lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    strokes = []
    for i in range(1, count):
        x, y, w, h, _area = (int(v) for v in stats[i])
        mid = y + h / 2 - row0
        cx = system.x0 + x + w / 2
        # a slash runs from the second line to the fourth; a flag, the
        # stroke of a clef or of a 4 is shorter, taller or off the middle
        if 1.7 * il <= h <= 2.75 * il and 1.0 * il <= w <= 3.0 * il and abs(mid - 2 * il) < 0.6 * il \
                and not any(a - 0.2 * il <= cx <= b + 0.2 * il for a, b in blocked):
            strokes.append({"x": float(system.x0 + x), "x1": float(system.x0 + x + w), "cx": cx,
                            "top": y - row0, "foot": y + h - row0, "open": None})
    strokes.sort(key=lambda s: s["x"])
    out: list[dict] = []
    for s in strokes:
        if out and s["x"] - out[-1]["x"] < 2.1 * il and out[-1]["open"] is None:
            first = out[-1]
            first["open"] = "half" if s["x"] - first["x"] < 1.4 * il else "whole"
            first["x1"] = s["x1"]
            first["cx"] = (first["x"] + s["x1"]) / 2
        else:
            out.append(s)
    return out


def stemmed(system: System, s: dict) -> bool:
    """A stem on a slash: a column of ink most of two spaces long, down
    from its foot at the left or up from its top at the right. (The
    staff lines it crosses are thin: under a plain slash a column is a
    fifth ink at most.)"""
    il = system.il
    w = system.strip.shape[1]

    def column(xc: float, ya: float, yb: float) -> bool:
        rows = system.band(ya, yb)
        if not rows.size:
            return False
        for x in range(int(xc - 0.4 * il) - system.x0, int(xc + 0.4 * il) - system.x0 + 1):
            if 0 <= x < w and rows[:, max(x - 1, 0):x + 2].any(axis=1).mean() > 0.8:
                return True
        return False
    return column(s["x"], s["foot"] + 0.3 * il, s["foot"] + 2.0 * il) \
        or column(s["x1"], s["top"] - 2.0 * il, s["top"] - 0.3 * il)


def _box(el: ET.Element) -> tuple[float, float, float, float] | None:
    b = el.find("bounds")
    if b is None:
        return None
    return float(b.get("x")), float(b.get("y")), float(b.get("w")), float(b.get("h"))


def _played_xs(el: ET.Element) -> list[float]:
    """Centres of the heads and rests Audiveris found on the system's
    first staff."""
    staff = el.find(".//staff")
    sid = staff.get("id") if staff is not None else None
    xs = []
    for tag in ("head-chord", "head", "rest"):
        for e in el.iter(tag):
            if sid is not None and e.get("staff") not in (None, sid):
                continue
            b = _box(e)
            if b:
                xs.append(b[0] + b[2] / 2)
    return xs


def page_slashes(omr: Path) -> dict[str, dict[int, dict]]:
    """For each sheet, for each system (by its place among the sheet's
    systems, as `lead_chords` counts them), the slashes of the system's
    first staff, each with `stem`, and the x of what Audiveris found
    played on that staff: {sheet: {system: {"slashes": [...], "played":
    [...]}}}."""
    from PIL import Image

    out: dict[str, dict[int, dict]] = {}
    with zipfile.ZipFile(omr) as z:
        sheets = sorted({n.split("/")[0] for n in z.namelist() if n.startswith("sheet#")},
                        key=lambda s: int(s.split("#")[1]))
        for name in sheets:
            root = ET.fromstring(z.read(f"{name}/{name}.xml").decode("utf-8", "replace"))
            ink, ceiling = None, 0.0
            for si, el in enumerate(root.iter("system")):
                staff = el.find(".//staff")
                if staff is None or len(staff.findall("lines/line")) < 5 or not el.findall("stack"):
                    continue
                if ink is None:
                    ink = np.asarray(Image.open(io.BytesIO(
                        z.read(f"{name}/BINARY.png"))).convert("L")) < 128
                s = System(ink, el, ceiling)
                last = list(el.iter("staff"))[-1].findall("lines/line")[-1]
                ceiling = max(float(p.get("y")) for p in last.findall("point")) + 1.5 * s.il
                # the clef, key and time at the head of the line are no slashes
                blocked = [(b[0], b[0] + b[2]) for tag in ("clef", "key", "time-whole", "time-pair")
                           for b in map(_box, el.iter(tag)) if b]
                slashes = read_slashes(s, blocked)
                for sl in slashes:
                    sl["stem"] = stemmed(s, sl)
                out.setdefault(name, {})[si] = {"slashes": slashes, "played": _played_xs(el),
                                                "il": s.il}
    return out


def _staff_of(note: ET.Element) -> str:
    return note.findtext("staff") or "1"


def _meter(measures: list[ET.Element]) -> list[tuple[int, int, int, str, int]]:
    """(beats, beat type, divisions, staff-1 clef sign, staff-1 key
    fifths) in force at each measure."""
    beats, beat_type, div, sign, fifths = 4, 4, 1, "G", 0
    out = []
    for m in measures:
        for a in m.findall("attributes"):
            d = a.findtext("divisions")
            if d and int(d) > 0:
                div = int(d)
            t = a.find("time")
            if t is not None and t.findtext("beats", "").isdigit() and t.findtext("beat-type", "").isdigit():
                beats, beat_type = int(t.findtext("beats")), int(t.findtext("beat-type"))
            for c in a.findall("clef"):
                if c.get("number", "1") == "1" and c.findtext("sign"):
                    sign = c.findtext("sign")
            for k in a.findall("key"):
                if k.get("number", "1") == "1" and (k.findtext("fifths") or "").lstrip("-").isdigit():
                    fifths = int(k.findtext("fifths"))
        out.append((beats, beat_type, div, sign, fifths))
    return out


def _key_alter(step: str, fifths: int) -> int:
    """The alteration the key signature gives a step (a slash written
    with the key's own pitch shows no accidental)."""
    if fifths < 0:
        return -1 if "BEADGCF".index(step) < -fifths else 0
    return 1 if "FCGDAEB".index(step) < fifths else 0


def _staff_free(measure: ET.Element) -> bool:
    """Nothing played on staff 1: no notes there, only rests or nothing."""
    return not any(n.find("rest") is None for n in measure.findall("note") if _staff_of(n) == "1")


def slash_bars(omr: Path, hbars: list[dict]) -> list[dict]:
    """The printed bars of beat slashes: each bar of the page map with
    `slashes` (the plain slashes in it, left to right)."""
    try:
        from app.structure_marks import page_measure_map
    except ImportError:
        from structure_marks import page_measure_map
    found = page_slashes(omr)
    out = []
    for b in page_measure_map(omr, hbars):
        row = found.get(b["sheet_name"], {}).get(b["system"])
        if not row or b.get("count", 1) != 1:
            continue
        il = row["il"]
        mine = [s for s in row["slashes"] if b["x0"] <= s["cx"] < b["x1"]]
        if not mine:
            continue
        if any(s["stem"] or s["open"] for s in mine):
            continue
        # a head or a rest on the staff: a written rhythm, or notes
        if any(b["x0"] + 0.5 * il < x < b["x1"] - 0.5 * il for x in row["played"]):
            continue
        out.append(dict(b, slashes=mine))
    return out


def _slash_note(step: str, alter: int, octave: int, duration: int, voice: str) -> ET.Element:
    n = ET.Element("note")
    p = ET.SubElement(n, "pitch")
    ET.SubElement(p, "step").text = step
    if alter:
        ET.SubElement(p, "alter").text = str(alter)
    ET.SubElement(p, "octave").text = str(octave)
    ET.SubElement(n, "duration").text = str(duration)
    ET.SubElement(n, "voice").text = voice
    ET.SubElement(n, "type").text = "quarter"
    ET.SubElement(n, "stem").text = "none"
    ET.SubElement(n, "notehead").text = "slash"
    ET.SubElement(n, "staff").text = "1"
    return n


def _fill(measure: ET.Element, beats: int, div: int, sign: str, fifths: int) -> None:
    """Staff 1 of the measure becomes `beats` quarter slashes."""
    # the rests the engines wrote for an empty staff 1 go, with the
    # backup that followed them
    kids = list(measure)
    gone = 0
    for k, el in enumerate(kids):
        if el.tag == "note" and _staff_of(el) == "1":
            measure.remove(el)
            if el.find("chord") is None:
                gone += int(el.findtext("duration") or 0)
        elif el.tag == "backup" and gone:
            back = int(el.findtext("duration") or 0)
            if back <= gone:
                measure.remove(el)
            else:
                el.find("duration").text = str(back - gone)
            gone = 0
    used = {n.findtext("voice") for n in measure.findall("note")}
    voice = next(str(v) for v in range(1, 20) if str(v) not in used)
    step, octave = MIDDLE_LINE.get(sign, MIDDLE_LINE["G"])
    new = [_slash_note(step, _key_alter(step, fifths), octave, div, voice) for _ in range(beats)]
    if any(el.tag in ("note", "forward") for el in measure):
        back = ET.Element("backup")
        ET.SubElement(back, "duration").text = str(beats * div)
        new.append(back)
    at = next((k for k, el in enumerate(measure) if el.tag in ("note", "backup", "forward")),
              len(measure))
    for k, el in enumerate(new):
        el.tail = "\n      "
        measure.insert(at + k, el)


def place(omr_path: Path, result_path: Path, hbars: list[dict] | None = None,
          verbose: bool = False) -> int:
    """Write the beat slashes of the page into staff 1 of a two-staff
    (or one-staff) single-part score. Returns the bars written."""
    try:
        from app.fix_hbars import _measure_index_by_number, detect_hbars
    except ImportError:
        from fix_hbars import _measure_index_by_number, detect_hbars
    omr_path, result_path = Path(omr_path), Path(result_path)
    if hbars is None:
        hbars = detect_hbars(omr_path)
    bars = slash_bars(omr_path, hbars)
    if not bars:
        return 0
    tree = ET.parse(result_path)
    parts = tree.getroot().findall("part")
    if len(parts) != 1:
        return 0
    measures = parts[0].findall("measure")
    meters = _meter(measures)
    by_number = _measure_index_by_number(measures)

    def fits(b: dict, i: int) -> bool:
        beats, beat_type, *_rest = meters[i]
        return beat_type == 4 and len(b["slashes"]) == beats and _staff_free(measures[i])

    written = 0
    for sheet in dict.fromkeys(b["sheet_name"] for b in bars):
        mine = [b for b in bars if b["sheet_name"] == sheet]

        def agree(k: int) -> int:
            n = 0
            for b in mine:
                m = by_number.get(b["number"])
                if m is not None and 0 <= m + k < len(measures) and fits(b, m + k):
                    n += 1
            return n
        shift = max(range(-MAX_SHIFT, MAX_SHIFT + 1), key=lambda k: (agree(k), -abs(k)))
        if verbose and shift:
            print(f"  {sheet}: the score runs {shift:+d} bars from the printed numbers")
        for b in mine:
            m = by_number.get(b["number"])
            if m is None or not 0 <= m + shift < len(measures):
                continue
            i = m + shift
            if not fits(b, i):
                if verbose:
                    print(f"  printed bar {b['number']}: {len(b['slashes'])} slashes, "
                          f"score bar {measures[i].get('number')} does not take them")
                continue
            beats, _bt, div, sign, fifths = meters[i]
            _fill(measures[i], beats, div, sign, fifths)
            written += 1
            if verbose:
                print(f"  printed bar {b['number']} -> score bar {measures[i].get('number')}: "
                      f"{beats} slashes")
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    work, result = Path(args[0]), Path(args[1])
    omr = work if work.suffix == ".omr" else next(work.glob("*.omr"))
    print(f"{place(omr, result, verbose='-v' in sys.argv)} slash bars written")


if __name__ == "__main__":
    main()
