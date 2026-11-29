"""Rhythm slashes with stems, read from the page ink, written into a bar.

A comping part prints some bars in rhythm notation: slash heads on the
middle line WITH stems and flags, mixed with rests, the player comping
the chord names above in that rhythm. Audiveris reads the rests and no
slash head, so the bar comes out of the engines as rests with holes.
(`slash_bars` writes the plain beat slashes and leaves any bar with a
stemmed slash to this module.)

A stemmed slash is found by `slash_bars.read_slashes` and
`slash_bars.stemmed`, on the system's first staff, where no head
Audiveris read covers it. Its length comes from the ink at its stem: no
flag or beam is a quarter (a half when the slash is open), each flag or
beam a level shorter. The bar is rewritten only when it all agrees:

  - the score's bar holds rests and nothing else on that staff, in one
    voice, and they are the rests Audiveris found there on the page;
  - the slashes and those rests, laid end to end in the order the page
    prints them (by x), add up to the bar exactly.

Then the staff becomes that one voice: slash notes on the middle line
with <notehead>slash</notehead>, the rests between them. The other staff
of such a bar prints the same rhythm with real heads; when Audiveris
scattered it over several voices and its notes and rests, ordered by x,
make one voice that adds up to the bar, it is written as that one voice.
"""
from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from app import cross_staff as cs
from app.chord_names import System
from app.slash_bars import MIDDLE_LINE, read_slashes, stemmed

_TYPES = {Fraction(2): "half", Fraction(1): "quarter", Fraction(1, 2): "eighth",
          Fraction(1, 4): "16th", Fraction(1, 8): "32nd"}

# where a flag or beam is looked for beside a stem, in interlines from it
_FLAG_SCANS = (0.45, 0.6, 0.75, 0.9)
# rests and slashes closer than this along the bar are one moment: not a rhythm
_MIN_GAP_IL = 0.5
# a rest of the score stands where Audiveris found one on the page
_REST_MATCH_IL = 0.75


# --------------------------------------------------------------------------- #
# The page: stemmed slashes and their lengths
# --------------------------------------------------------------------------- #

def _stem(system: System, s: dict) -> tuple[str, float, float] | None:
    """(direction, x, tip) of the slash's stem, rows counted from the top
    line: down from its foot at the left, or up from its top at the right."""
    il = system.il
    w = system.strip.shape[1]
    best = None
    for direction, xc, start, step in (("down", s["x"], s["foot"] + 0.3 * il, 1),
                                       ("up", s["x1"], s["top"] - 0.3 * il, -1)):
        for x in range(int(xc - 0.4 * il) - system.x0, int(xc + 0.4 * il) - system.x0 + 1):
            if not 0 <= x < w:
                continue
            col = system.strip[:, max(x - 1, 0):x + 2].any(axis=1)
            row = int(system.up + start)
            n = 0
            while 0 <= row < len(col) and col[row]:
                row += step
                n += 1
            if n >= 1.7 * il and (best is None or n > best[0]):
                best = (n, direction, system.x0 + x, row - system.up - step)
    return None if best is None else best[1:]


def _flags(system: System, direction: str, x: float, tip: float, s: dict) -> int:
    """Flags or beams on a stem: the runs of ink a column beside it
    crosses between the head and the tip, staff lines not counted (a run
    no thicker than a line, on a line). The most found on either side."""
    il = system.il
    lines = [j * il for j in range(5)]
    if direction == "down":
        ya, yb = s["foot"] + 0.6 * il, tip + 0.3 * il
    else:
        ya, yb = tip - 0.3 * il, s["top"] - 0.6 * il
    rows = system.band(ya, yb)
    if not rows.size:
        return 0
    counts = []
    for side in (1, -1):
        found = []
        for off in _FLAG_SCANS:
            cx = int(round(x + side * off * il)) - system.x0
            if not 0 <= cx < rows.shape[1]:
                continue
            col = rows[:, cx]
            runs, start = [], None
            for r, v in enumerate(list(col) + [False]):
                if v and start is None:
                    start = r
                elif not v and start is not None:
                    runs.append((start, r))
                    start = None
            n = 0
            for a, b in runs:
                mid = ya + (a + b) / 2
                if b - a <= system.thick + 2 and min(abs(mid - y) for y in lines) <= system.thick + 1:
                    continue
                n += 1
            found.append(n)
        if found:
            counts.append(sorted(found)[len(found) // 2])
    return max(counts, default=0)


def _length(s: dict) -> Fraction | None:
    """In quarters."""
    if s["open"]:
        return Fraction(2) if s["flags"] == 0 and s["open"] == "half" else None
    return Fraction(1, 2 ** s["flags"]) if s["flags"] <= 3 else None


def _covered(s: dict, heads: list[tuple[float, float, float, float]], y0: float) -> bool:
    for hx, hy, hw, hh in heads:
        if hx < s["x1"] and s["x"] < hx + hw and hy < y0 + s["foot"] and y0 + s["top"] < hy + hh:
            return True
    return False


def page_rhythm_slashes(omr_path: Path) -> dict[str, dict[int, list[dict]]]:
    """The slashes no Audiveris head covers on the first staff of every
    system that prints at least one stemmed slash: {sheet: {system index:
    [{x, x1, cx, top, foot, open, stem, stem_x, tip, flags, length,
    y0}]}}. `stem` is "up", "down" or None (a plain beat slash); `top`,
    `foot` and `tip` are rows from the staff's top line, which is at page
    row `y0`; `length` is in quarters, or None when the ink gives none."""
    from PIL import Image

    out: dict[str, dict[int, list[dict]]] = {}
    with zipfile.ZipFile(omr_path) as z:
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
                sid = staff.get("id")
                blocked, heads = [], []
                for e in el.iter():
                    b = e.find("bounds") if e.tag in ("clef", "key", "time-whole", "time-pair",
                                                      "head") else None
                    if b is None:
                        continue
                    box = tuple(float(b.get(k)) for k in ("x", "y", "w", "h"))
                    if e.tag == "head":
                        if e.get("staff") == sid:
                            heads.append(box)
                    else:
                        blocked.append((box[0], box[0] + box[2]))
                found = []
                for sl in read_slashes(s, blocked):
                    sl["system_id"] = el.get("id")
                    sl["y0"] = y0 = s.top(sl["cx"])
                    if _covered(sl, heads, y0):
                        continue
                    sl["stem"], sl["stem_x"], sl["tip"], sl["flags"] = None, None, None, 0
                    if stemmed(s, sl):
                        stem = _stem(s, sl)
                        if stem is None:
                            continue                # no stem a head's length can be read from
                        sl["stem"], sl["stem_x"], sl["tip"] = stem
                        sl["flags"] = _flags(s, *stem, sl)
                    sl["length"] = _length(sl)
                    found.append(sl)
                if any(sl["stem"] for sl in found):
                    out.setdefault(name, {})[si] = found
    return out


def slash_onsets(omr_path: Path, result_path: Path) -> dict[str, dict[int, list[tuple[float, float]]]]:
    """(left, centre) of the stemmed slashes `place` wrote into the score,
    by sheet and system index (the system's place among the sheet's
    systems): moments a chord name over the bar stands on, which
    Audiveris's own onsets lack. A bar counts when staff 1 of its score
    bar holds as many stemmed slash notes as the page prints there."""
    found = page_rhythm_slashes(Path(omr_path))
    if not found:
        return {}
    root = ET.parse(result_path).getroot()
    out: dict[str, dict[int, list[tuple[float, float]]]] = {}
    for measures, ps in cs._paired_systems(root, Path(omr_path)):
        for si, row in found.get(ps.sheet, {}).items():
            if not row or row[0]["system_id"] != ps.system.get("id"):
                continue
            for k, (left, right) in enumerate(ps.stacks):
                mine = [s for s in row if s["stem"] and left <= s["cx"] < right]
                written = [n for n in cs._staff_notes(measures[k], "1")
                           if n.findtext("notehead") == "slash"
                           and n.findtext("stem") in ("up", "down")]
                if mine and len(written) == len(mine):
                    out.setdefault(ps.sheet, {}).setdefault(si, []).extend(
                        (s["x"], s["cx"]) for s in mine)
    return out


# --------------------------------------------------------------------------- #
# The score: one voice of slashes and rests, laid end to end
# --------------------------------------------------------------------------- #

_REST_SHAPES = {"WHOLE_REST": Fraction(4), "HALF_REST": Fraction(2),
                "QUARTER_REST": Fraction(1), "EIGHTH_REST": Fraction(1, 2),
                "ONE_16TH_REST": Fraction(1, 4), "ONE_32ND_REST": Fraction(1, 8)}


def _page_rests(ps, k: int, staff: int) -> list[tuple[float, Fraction]] | None:
    """(x, length in quarters) of the rests Audiveris found on `staff` of
    stack `k`, left to right, or None when one has no length it can be
    sure of (a shape not known, or a dot)."""
    left, right = ps.stacks[k]
    out = []
    for e in ps.inters.values():
        if e.tag != "rest":
            continue
        b = cs._bounds(e)
        if b is None or not left <= b[0] < right or ps.staff_number(e) != staff \
                or cs._off_staff(e):
            continue
        length = _REST_SHAPES.get(e.get("shape"))
        if length is None or ps.linked(e.get("id"), "augmentation"):
            return None
        out.append((b[0], length))
    return sorted(out)


def _groups(measure, staff: str) -> list[list]:
    """The notes of `staff`, each with the chord notes that follow it."""
    out: list[list] = []
    for n in measure.findall("note"):
        if cs._note_staff(n) != staff:
            continue
        if n.find("chord") is not None and out:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _voice(group: list) -> str:
    return (group[0].findtext("voice") or "1").strip()


def _rebuild(measure, staff: str, sequence: list[list], voice: str) -> None:
    """Staff `staff` of the measure becomes `sequence`, one voice laid end
    to end from the bar's start; every other voice keeps its notes at
    their times. Voices are written staff by staff, each after a backup
    to the bar's start with forwards over its gaps; each direction or
    harmony goes into the first voice, before its first note at or after
    the direction's time."""
    lines: dict[tuple[str, str], list[tuple[int, list]]] = {}
    others: list[tuple[int, int, ET.Element]] = []
    head, tail = [], []
    now, last, seen_note = 0, None, False
    for order, el in enumerate(list(measure)):
        if el.tag == "note":
            seen_note = True
            if el.find("chord") is not None and last is not None:
                last.append(el)
                continue
            last = [el]
            lines.setdefault((cs._note_staff(el), _voice(last)), []).append((now, last))
            if el.find("grace") is None:
                now += cs._duration(el)
        elif el.tag == "backup":
            now -= cs._duration(el)
        elif el.tag == "forward":
            now += cs._duration(el)
        elif el.tag == "barline" and el.get("location") != "left":
            tail.append(el)
        elif el.tag in ("attributes", "print", "barline") and not seen_note:
            head.append(el)
        else:
            others.append((now, order, el))
    lines = {key: groups for key, groups in lines.items() if key[0] != staff}
    t = 0
    mine = []
    for group in sequence:
        for n in group:
            n.find("voice").text = voice
        mine.append((t, group))
        t += cs._duration(group[0])
    lines[(staff, voice)] = mine
    for el in list(measure):
        measure.remove(el)
    for el in head:
        measure.append(el)
    others.sort(key=lambda o: (o[0], o[1]))

    def key(k):
        return tuple(int(p) if p.isdigit() else 99 for p in k)
    t = 0
    for i, (st, v) in enumerate(sorted(lines, key=key)):
        if i and t:
            back = ET.SubElement(measure, "backup")
            ET.SubElement(back, "duration").text = str(t)
            t = 0
        for at, group in lines[(st, v)]:
            while i == 0 and others and others[0][0] <= at:
                measure.append(others.pop(0)[2])
            if at != t:
                step = ET.SubElement(measure, "forward" if at > t else "backup")
                ET.SubElement(step, "duration").text = str(abs(at - t))
                if at > t:
                    ET.SubElement(step, "voice").text = v
                    ET.SubElement(step, "staff").text = st
                t = at
            for n in group:
                measure.append(n)
            if group[0].find("grace") is None:
                t += cs._duration(group[0])
        if i == 0:
            for o in others:
                measure.append(o[2])
            others = []
    for el in tail:
        measure.append(el)


def _slash_note(step: str, alter: int, octave: int, length: Fraction, divisions: int,
                voice: str, stem: str, x: float) -> ET.Element:
    n = ET.Element("note", {"default-x": str(round(x))})
    p = ET.SubElement(n, "pitch")
    ET.SubElement(p, "step").text = step
    if alter:
        ET.SubElement(p, "alter").text = str(alter)
    ET.SubElement(p, "octave").text = str(octave)
    ET.SubElement(n, "duration").text = str(int(length * divisions))
    ET.SubElement(n, "voice").text = voice
    ET.SubElement(n, "type").text = _TYPES[length]
    ET.SubElement(n, "stem").text = stem
    ET.SubElement(n, "notehead").text = "slash"
    ET.SubElement(n, "staff").text = "1"
    return n


def _one_voice(measure, staff: str, bar: int) -> list[list] | None:
    """The notes and rests of `staff` ordered by their place along the bar
    (default-x), when they are in more than one voice now and laid end to
    end make exactly the bar (`bar` in divisions); else None. Two at one
    place, a grace or cue note, or one with no place: None."""
    groups = _groups(measure, staff)
    if len({_voice(g) for g in groups}) < 2:
        return None
    if any(n.find("grace") is not None or n.find("cue") is not None for g in groups for n in g):
        return None
    if sum(cs._duration(g[0]) for g in groups) != bar:
        return None
    try:
        xs = [float(g[0].get("default-x")) for g in groups]
    except (TypeError, ValueError):
        return None
    order = sorted(range(len(groups)), key=lambda i: xs[i])
    if any(xs[b] - xs[a] < 10 * _MIN_GAP_IL for a, b in zip(order, order[1:])):
        return None             # default-x is in tenths of an interline
    return [groups[i] for i in order]


def _rhythm(il: float, rests: list[tuple[float, Fraction]] | None, slashes: list[dict],
            groups: list[list], divisions: int, bar: Fraction) -> list[tuple[float, object]] | None:
    """Staff 1 of the bar as the page prints it: (x, slash or rest group)
    left to right, when the score's notes there are exactly the page's
    rests (`rests`, Audiveris's), each slash is stemmed and has a length,
    and all of it laid end to end is the bar (`bar` in quarters)."""
    if rests is None or not slashes or len(rests) != len(groups):
        return None
    if any(len(g) != 1 or g[0].find("rest") is None for g in groups):
        return None
    if any(Fraction(cs._duration(g[0]), divisions) != length
           for (_x, length), g in zip(rests, groups)):
        return None
    if any(s["stem"] is None or s["length"] is None for s in slashes):
        return None             # a plain beat slash among them: not this notation
    if any((s["length"] * divisions).denominator != 1 for s in slashes):
        return None
    items = sorted([(x, g) for (x, _l), g in zip(rests, groups)]
                   + [(s["x"], s) for s in slashes], key=lambda it: it[0])
    if any(b[0] - a[0] < _MIN_GAP_IL * il for a, b in zip(items, items[1:])):
        return None
    total = sum(it[1]["length"] if isinstance(it[1], dict)
                else Fraction(cs._duration(it[1][0]), divisions) for it in items)
    return items if total == bar else None


def place(omr_path: Path, result_path: Path, verbose: bool = False) -> int:
    """Write the stemmed rhythm slashes of the page into staff 1 of a
    two-staff single-part score, and staff 2 of each bar written as one
    voice when it adds up. Returns the bars written."""
    omr_path, result_path = Path(omr_path), Path(result_path)
    found = page_rhythm_slashes(omr_path)
    if not found:
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    parts = root.findall("part")
    if len(parts) != 1:
        return 0
    part = parts[0]
    meters = cs._meters(part)
    clefs = cs._clefs_by_measure(part)
    fifths_of = cs._fifths_by_measure(part)
    written = 0
    for measures, ps in cs._paired_systems(root, omr_path):
        si = ps.system.get("id")
        row = [s for r in found.get(ps.sheet, {}).values() for s in r if s["system_id"] == si]
        if len(ps.staff_ids) != 2 or not row:
            continue
        for k, (left, right) in enumerate(ps.stacks):
            mine = [s for s in row if left <= s["cx"] < right]
            if not any(s["stem"] for s in mine):
                continue
            measure = measures[k]
            divisions, beats, beat_type = meters[id(measure)]
            bar = Fraction(beats) * 4 / beat_type
            clef = clefs.get(id(measure), {}).get("1")
            items = _rhythm(ps.il, _page_rests(ps, k, 1), mine, _groups(measure, "1"),
                            divisions, bar)
            if items is None or clef is None:
                if verbose:
                    print(f"  {ps.sheet} system {si} bar {measure.get('number')}: "
                          f"{len(mine)} slash(es) do not add up with the rests, left as read")
                continue
            target = cs._bottom_line(clef) + 4
            step, octave = cs._STEPS[target % 7], target // 7
            alter = cs._key_alter(fifths_of.get(id(measure), 0), step)
            voice = min((_voice(g) for g in _groups(measure, "1")), default="1")
            tenth = ps.il / 10
            sequence = [[_slash_note(step, alter, octave, it["length"], divisions, voice,
                                     it["stem"], (x - left) / tenth)]
                        if isinstance(it, dict) else it for x, it in items]
            _rebuild(measure, "1", sequence, voice)
            other = _one_voice(measure, "2", int(bar * divisions))
            if other is not None:
                _rebuild(measure, "2", other, min(_voice(g) for g in other))
            written += 1
            if verbose:
                print(f"  {ps.sheet} system {si} bar {measure.get('number')}: "
                      f"{len(mine)} rhythm slash(es) written"
                      + ("; staff 2 as one voice" if other is not None else ""))
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


