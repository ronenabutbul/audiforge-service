"""Bars and key signatures of the Audiveris export, checked system by
system against what the page prints.

Audiveris exports one measure per stack it found, except a stack it marked
CAUTIONARY (the courtesy signature after a system's last barline). Two
readings go wrong at a system's end, and both shift every bar after them:

- a real bar marked CAUTIONARY: tied whole-note chords after the last
  barline but one, with no heads found, look like the space a courtesy
  signature takes. A bar ends at a barline and a courtesy signature does
  not, and `structure_marks.page_measure_map` already counts that stack as
  a bar; the export lost it, so a "?" bar of silence goes in its place;
- a courtesy key change cut off as a stack of its own, not marked
  CAUTIONARY: the export makes it a measure (one sharp of three read as a
  note, the key given to one staff only). The page map counts no bar
  there; a stack narrower than a bar of music is taken out.

Keys: every system reprints the key signature at its start on every
staff, so the system's header states the key in force there. Audiveris
does not export a courtesy cancel (naturals after the last barline), and
it can read a note's accidental at a system's start as a key on one staff.
At each system start the key the export has in force is set to what the
header prints: its key, or no sharps or flats when the header has none and
either the system before announced a cancel or no key was in force before.

Everything here works only when the result still has the export's shape:
as many lines as the page has systems, and each line as many measures as
the system has exported stacks. Anything else is left as it is.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction
from pathlib import Path

# A stack narrower than this many interlines holds no bar of music, only
# a signature (three sharps, or a key of three flats with its naturals,
# measure 3.5-5.4). Same bound as fix_hbars.SIGNATURE_STACK_MAX_IL.
SIGNATURE_STACK_MAX_IL = 6.0


# -- the page ---------------------------------------------------------------

def _sheet_names(z: zipfile.ZipFile) -> list[str]:
    return sorted({n.split("/")[0] for n in z.namelist() if n.startswith("sheet#")},
                  key=lambda s: int(s.split("#")[1]))


def _x_end(el) -> float | None:
    b = el.find("bounds")
    if b is None:
        return None
    return float(b.get("x")) + float(b.get("w"))


def _key_value(inter) -> int | None:
    """Fifths of a key inter; a cancel (naturals only) is 0."""
    if inter is None:
        return None
    if inter.get("fifths") is not None:
        return int(inter.get("fifths"))
    if (inter.get("shape") or "").startswith("KEY_CANCEL"):
        return 0
    return None


def page_systems(omr_path: Path) -> list[dict]:
    """Per system in reading order: its stacks (left, right, special), the
    key each staff's header prints (None when it prints none), and the
    courtesy key announced after the last barline (None when none)."""
    systems = []
    with zipfile.ZipFile(omr_path) as z:
        for name in _sheet_names(z):
            root = ET.fromstring(z.read(f"{name}/{name}.xml").decode("utf-8", "replace"))
            interline = root.find("scale/interline")
            il = float(interline.get("main")) if interline is not None else 0.0
            for si, system in enumerate(root.iter("system")):
                staves = [st for st in system.iter("staff")
                          if len(st.findall("lines/line")) >= 5]
                if not staves:
                    continue
                inters = {}
                sig = system.find("sig/inters")
                if sig is not None:
                    inters = {e.get("id"): e for e in sig}
                headers, last_bar = [], {}
                for st in staves:
                    header = st.find("header")
                    key = inters.get(header.findtext("key")) if header is not None else None
                    headers.append(_key_value(key))
                    ends = [_x_end(inters[b]) for b in (st.findtext("barlines") or "").split()
                            if b in inters and _x_end(inters[b]) is not None]
                    last_bar[st.get("id")] = max(ends, default=None)
                courtesy = set()
                for e in inters.values():
                    if e.tag != "key":
                        continue
                    edge = last_bar.get(e.get("staff"))
                    b = e.find("bounds")
                    if edge is not None and b is not None and float(b.get("x")) > edge - 2:
                        value = _key_value(e)
                        if value is not None:
                            courtesy.add(value)
                systems.append({
                    "sheet": name, "index": si, "interline": il,
                    "stacks": [(float(s.get("left")), float(s.get("right")), s.get("special"))
                               for s in system.findall("stack")],
                    "header_keys": headers,
                    "courtesy": courtesy.pop() if len(courtesy) == 1 else None,
                })
    return systems


# -- the score --------------------------------------------------------------

def _lines(measures) -> list[list]:
    lines: list[list] = []
    for i, m in enumerate(measures):
        p = m.find("print")
        if i == 0 or (p is not None and (p.get("new-system") == "yes"
                                         or p.get("new-page") == "yes")):
            lines.append([])
        lines[-1].append(m)
    return lines


def _bar_duration(measures, upto) -> int:
    """Divisions of a full bar in the meter in force at `upto`."""
    divisions, beats, beat_type = 1, 4, 4
    for m in measures:
        for attrs in m.findall("attributes"):
            divisions = int(attrs.findtext("divisions") or divisions)
            t = attrs.find("time")
            if t is not None and (t.findtext("beats") or "").isdigit():
                beats, beat_type = int(t.findtext("beats")), int(t.findtext("beat-type"))
        if m is upto:
            break
    return int(Fraction(divisions * 4 * beats, beat_type))


def _filler(duration: int, staves: int):
    """A bar the export lost: whole-bar silence on every staff with a "?"
    over it, so a proofreader sees the page has music here."""
    m = ET.Element("measure")
    direction = ET.SubElement(m, "direction", placement="above")
    ET.SubElement(ET.SubElement(direction, "direction-type"), "words",
                  {"font-weight": "bold"}).text = "?"
    for staff in range(1, staves + 1):
        if staff > 1:
            ET.SubElement(ET.SubElement(m, "backup"), "duration").text = str(duration)
        note = ET.SubElement(m, "note")
        ET.SubElement(note, "rest", measure="yes")
        ET.SubElement(note, "duration").text = str(duration)
        ET.SubElement(note, "voice").text = str(1 + 4 * (staff - 1))
        if staves > 1:
            ET.SubElement(note, "staff").text = str(staff)
    return m


def _staves(part) -> int:
    for attrs in part.iter("attributes"):
        if attrs.findtext("staves"):
            return int(attrs.findtext("staves"))
    return 1


def _bars_by_stack(omr_path: Path, hbars: list[dict]) -> dict[int, int]:
    """Printed bars per stack ordinal, as the page map counts them."""
    from app.structure_marks import page_measure_map
    out: dict[int, int] = {}
    for entry in page_measure_map(omr_path, hbars):
        out[entry["stack"]] = out.get(entry["stack"], 0) + 1
    return out


def _stack_measures(sy: dict, line: list) -> list[list] | None:
    """The export's measures of one line, grouped by the printed stack each
    came from (none for a CAUTIONARY stack). A multirest is one stack on
    the page and as many measures as its count in the export, which writes
    it out bar by bar. None when the line does not fit its system."""
    groups, i = [], 0
    for *_, special in sy["stacks"]:
        if special == "CAUTIONARY":
            groups.append([])
            continue
        if i >= len(line):
            return None
        count = 1
        if special == "MULTI_REST":
            text = line[i].findtext(".//multiple-rest") or ""
            count = max(int(text), 1) if text.isdigit() else 1
        groups.append(line[i:i + count])
        i += count
    return groups if i == len(line) else None


def _shape_matches(systems, lines, written_out: bool = False) -> bool:
    """One measure per printed stack, line by line. `written_out` also
    takes a multirest the export wrote out bar by bar."""
    if len(systems) != len(lines):
        return False
    if written_out:
        return all(_stack_measures(sy, line) is not None
                   for sy, line in zip(systems, lines))
    return all(len(line) == sum(1 for *_, sp in sy["stacks"] if sp != "CAUTIONARY")
               for sy, line in zip(systems, lines))


def repair_bars(omr_path: Path, result_path: Path, hbars: list[dict] | None = None,
                insert: bool = True) -> tuple[int, int]:
    """Put back the bars the export lost at a system's end and take out the
    courtesy signatures it made into bars. Returns (inserted, removed).
    `insert=False` only takes out: for the export kept as a second read,
    whose missing bars another step grafts by aligning it with the result
    (a "?" bar there would be grafted as music the base lacks)."""
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None:
        return 0, 0
    inserted, removed = fit_system_ends(part, page_systems(omr_path),
                                        _bars_by_stack(omr_path, hbars or []), insert)
    if inserted or removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return inserted, removed


def fit_system_ends(part, systems: list[dict], bars: dict[int, int],
                    insert: bool = True) -> tuple[int, int]:
    """`repair_bars` on a parsed part: `systems` from `page_systems`,
    `bars` the printed bars per stack ordinal (page map)."""
    measures = part.findall("measure")
    lines = _lines(measures)
    if not _shape_matches(systems, lines, written_out=True):
        return 0, 0
    staves = _staves(part)
    inserted = removed = 0
    ordinal = 0
    for sy, line in zip(systems, lines):
        exported = iter(_stack_measures(sy, line))
        last = None
        for left, right, special in sy["stacks"]:
            group = next(exported)
            printed = bars.get(ordinal, 0)
            ordinal += 1
            if special == "CAUTIONARY":
                # the page map saw a bar closed by a barline here
                if insert and printed == 1 and last is not None:
                    at = list(part).index(last) + 1
                    filler = _filler(_bar_duration(measures, last), staves)
                    part.insert(at, filler)
                    last = filler
                    inserted += 1
                continue
            measure = group[0]
            narrow = right - left < SIGNATURE_STACK_MAX_IL * sy["interline"]
            if printed == 0 and narrow and len(line) > 1 and (
                    measure is line[-1] or measure.find("note") is None):
                # at the line's end a courtesy signature; inside the line a
                # time or key change cut off as a strip of its own, which
                # the export wrote as a bar with nothing in it
                _drop_measure(part, measure)
                removed += 1
                continue
            last = group[-1]
    if inserted or removed:
        _renumber(part)
    return inserted, removed


def _drop_measure(part, measure) -> None:
    """Take out an invented measure, keeping what its first child says
    about layout: a measure's <print> or a meter change it carries moves to
    the next one when that has none. Its key goes: the key the page prints
    is set by `repair_keys` from the next system's header."""
    children = list(part)
    i = children.index(measure)
    following = children[i + 1] if i + 1 < len(children) else None
    if following is not None:
        attrs = measure.find("attributes")
        time = attrs.find("time") if attrs is not None else None
        if time is not None and following.find("attributes/time") is None:
            target = following.find("attributes")
            if target is None:
                target = ET.Element("attributes")
                following.insert(0, target)
            target.append(copy.deepcopy(time))
    part.remove(measure)


def _renumber(part) -> None:
    for n, m in enumerate(part.findall("measure"), start=1):
        m.set("number", str(n))


# -- keys -------------------------------------------------------------------

def _keys_in(measure) -> dict[str, int]:
    """Keys a measure sets: staff number ("1", "2", ...) or "*" for all."""
    out = {}
    for attrs in measure.findall("attributes"):
        for key in attrs.findall("key"):
            fifths = key.findtext("fifths")
            if fifths is not None and fifths.lstrip("-").isdigit():
                out[key.get("number") or "*"] = int(fifths)
    return out


def _set_keys(measure, keys: list[int]) -> None:
    """Replace the measure's keys with `keys` (one per staff), written once
    for all staves when they agree."""
    attrs = measure.find("attributes")
    if attrs is None:
        attrs = ET.Element("attributes")
        measure.insert(0, attrs)
    for other in measure.findall("attributes"):
        for key in other.findall("key"):
            other.remove(key)
    # MusicXML order: divisions before key, key before time
    at = 1 if attrs.find("divisions") is not None else 0
    if len(set(keys)) == 1:
        key = ET.Element("key")
        ET.SubElement(key, "fifths").text = str(keys[0])
        attrs.insert(at, key)
        return
    for staff, value in reversed(list(enumerate(keys, start=1))):
        key = ET.Element("key", number=str(staff))
        ET.SubElement(key, "fifths").text = str(value)
        attrs.insert(at, key)


def _expected_keys(systems) -> list[list[int | None]]:
    """Key per staff at each system's start, where the page says it."""
    out = []
    before: list[int | None] = []
    for k, sy in enumerate(systems):
        announced = systems[k - 1]["courtesy"] if k else None
        row = []
        for staff, header in enumerate(sy["header_keys"]):
            prior = before[staff] if staff < len(before) else None
            if header is not None:
                row.append(header)
            elif announced == 0 or prior == 0:
                row.append(0)
            else:
                row.append(None)
        out.append(row)
        before = row
    return out


def repair_keys(omr_path: Path, result_path: Path) -> int:
    """Set the key in force at every system start to the one the page
    prints there, staff by staff. Returns the system starts changed."""
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None:
        return 0
    changed = fit_keys(part, page_systems(omr_path))
    if changed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return changed


def fit_keys(part, systems: list[dict]) -> int:
    """`repair_keys` on a parsed part, `systems` from `page_systems`."""
    lines = _lines(part.findall("measure"))
    if len(lines) != len(systems):
        return 0
    staves = _staves(part)
    changed = 0
    in_force = [None] * staves
    for expected, line in zip(_expected_keys(systems), lines):
        first = line[0]
        current = list(in_force)
        for staff_key, value in _keys_in(first).items():
            for s in range(staves):
                if staff_key == "*" or staff_key == str(s + 1):
                    current[s] = value
        if len(expected) == staves and all(v is not None for v in expected) \
                and expected != current:
            _set_keys(first, expected)
            changed += 1
        for m in line:
            for staff_key, value in _keys_in(m).items():
                for s in range(staves):
                    if staff_key == "*" or staff_key == str(s + 1):
                        in_force[s] = value
    return changed


# -- time signatures ----------------------------------------------------------

# A time-signature digit fills half the staff: from a line to the line two
# below it, give or take this much (interlines); its width is within
# DIGIT_W. Upper and lower digits stand centred over each other.
DIGIT_EDGE_IL = 0.45
DIGIT_W_IL = (0.7, 2.2)
DIGIT_ALIGN_IL = 0.6
# How far after a barline (or the header) a signature may start.
SIGNATURE_REACH_IL = 1.6
# A meter read from the page is written only when the bars it governs
# hold it: at least this share of them is exactly that long.
METER_SHARE_MIN = 0.5
DENOMINATORS = (2, 4, 8, 16)


def _ocr_digit(blob) -> set[int]:
    """Digits tesseract reads in one time-signature digit, over two page
    segmentation modes (a lone character, a raw line); may be empty."""
    import os
    import re
    import subprocess
    import cv2
    import numpy as np
    tesseract = os.environ.get("TESSERACT_BIN", "/opt/homebrew/bin/tesseract")
    img = 255 - blob.astype(np.uint8) * 255
    scale = 64 / img.shape[0]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", img)
    out = set()
    for psm in ("10", "13"):
        proc = subprocess.run([tesseract, "stdin", "stdout", "--psm", psm,
                               "-c", "tessedit_char_whitelist=0123456789"],
                              input=png.tobytes(), capture_output=True, timeout=60)
        digits = re.sub(r"\D", "", proc.stdout.decode("utf-8", "replace"))
        if digits and 0 < int(digits) <= 16:
            out.add(int(digits))
    return out


def _without_staff_lines(band, rows: list[float], il: float):
    """The band with its staff lines taken out: on each line's rows, ink
    goes unless a stroke crosses there (ink right above and below the
    line). A digit's crossbar lying on a line is kept by its stroke; the
    bare line between glyphs goes."""
    import numpy as np
    out = band.copy()
    half = max(1, int(round(0.12 * il)))
    reach = half + 2
    h = band.shape[0]
    for y in rows:
        y = int(round(y))
        lo, hi = max(y - half, 0), min(y + half + 1, h)
        above = band[max(y - reach - 1, 0):max(y - half, 0)].any(0) if y - half > 0 else \
            np.zeros(band.shape[1], bool)
        below = band[min(y + half + 1, h):min(y + reach + 2, h)].any(0)
        crossing = above | below
        for r in range(lo, hi):
            out[r] = band[r] & crossing
    return out


def _signature_blob(ink, x0: int, x1: int, lines: list[float], il: float):
    """The ink of a time signature standing in [x0, x1) on a staff whose
    five line heights are `lines`: (upper half, lower half, centre x), or
    None. The two digits touch at the middle line in many fonts, so the
    glyph is taken whole and cut there."""
    import cv2
    import numpy as np
    y0 = int(lines[0] - DIGIT_EDGE_IL * il)
    y1 = int(lines[4] + DIGIT_EDGE_IL * il) + 1
    band = ink[max(y0, 0):y1, max(x0, 0):x1].astype(np.uint8)
    if band.size == 0:
        return None
    band = _without_staff_lines(band, [y - max(y0, 0) for y in lines], il)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    keep = np.zeros_like(band)
    crumbs = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        # a barline, stem or beam runs out of the band; a digit stays in it
        if y == 0 or y + h >= band.shape[0]:
            continue
        if area < 0.3 * il * il:
            crumbs.append(k)
            continue
        keep[labels == k] = 1
    cols = np.where(keep.any(0))[0]
    if not len(cols):
        return None
    # the first glyph from the left: columns up to the first gap
    first = cols[0]
    last = first
    while last + 1 < keep.shape[1] and keep[:, last + 1].any():
        last += 1
    # taking the staff lines out cuts a 6, a 9 or a 3 where its bowl runs
    # along a line; the pieces cut off belong to the digit they stand in
    reach = int(round(0.3 * il))
    for k in crumbs:
        x, y, w, h, area = stats[k]
        if x >= first - reach and x + w - 1 <= last + reach and area >= 4:
            keep[labels == k] = 1
            first, last = min(first, x), max(last, x + w - 1)
    glyph = keep[:, first:last + 1]
    mid = int(round(lines[2] - y0))
    halves = []
    # each digit reaches its outer staff line: the top one from the first
    # line, the bottom one down to the fifth
    for half, outer, is_top in ((glyph[:mid], lines[0] - y0, True),
                                (glyph[mid:], lines[4] - y0 - mid, False)):
        rows = np.where(half.any(1))[0]
        if not len(rows):
            return None
        edge = rows[0] if is_top else rows[-1]
        if rows[-1] - rows[0] + 1 < 1.4 * il or abs(edge - outer) > DIGIT_EDGE_IL * il:
            return None
        halves.append(half[rows[0]:rows[-1] + 1])
    width = last - first + 1
    if not DIGIT_W_IL[0] * il <= width <= DIGIT_W_IL[1] * il:
        return None
    return halves[0], halves[1], x0 + (first + last) / 2


def _signature_at(ink, x: float, lines: list[float], il: float, span: bool = False):
    """(upper digit, lower digit) ink of a time signature printed on a
    staff right after x, or None. With `span`, the glyph's first and last
    page columns follow."""
    x0, x1 = int(x + 0.15 * il), int(x + (SIGNATURE_REACH_IL + DIGIT_W_IL[1]) * il)
    found = _signature_blob(ink, x0, x1, lines, il)
    if found is None:
        return None
    upper, lower, cx = found
    if cx - x > (SIGNATURE_REACH_IL + DIGIT_W_IL[1] / 2) * il:
        return None
    if span:
        half = (upper.shape[1] - 1) / 2
        return upper, lower, (cx - half, cx + half)
    return upper, lower


def time_signatures_on_page(omr_path: Path) -> list[list[tuple | None]]:
    """Per system, per stack: for a time signature that opens the stack on
    EVERY staff of the system, one (numerators, denominators) pair per
    staff, the digits tesseract reads in it (either set may be empty, and
    each carries the votes of every size read, see `_ocr_digit`); None
    where there is none. A signature is printed on each staff of a
    system; digit-sized shapes on one staff only are a note, an accidental
    or a rest."""
    return _read_signatures(_signature_ink(omr_path))


# Two digit glyphs are the same printed digit when their shapes, scaled to
# one size, overlap this much (intersection over union). Different digits
# of one font stay far below it (a 6 and an 8 of a handwritten font: 0.8).
SAME_DIGIT_IOU = 0.9
SAME_DIGIT_ASPECT = 0.15


def _digit_shape(blob):
    import cv2
    import numpy as np
    return cv2.resize(blob.astype(np.float32), (16, 24), interpolation=cv2.INTER_AREA) > 0.5


def _same_digit(a, b) -> bool:
    ra, rb = a.shape[1] / a.shape[0], b.shape[1] / b.shape[0]
    if abs(ra - rb) > SAME_DIGIT_ASPECT * max(ra, rb):
        return False
    sa, sb = _digit_shape(a), _digit_shape(b)
    return (sa & sb).sum() >= SAME_DIGIT_IOU * max((sa | sb).sum(), 1)


# A printed digit is a music font's digit when it overlaps one that much
# and the next best digit that much less. Measured on 800 glyphs of 38
# pieces: every match above these is the digit the page prints, and a
# clef, a rest or a note head stays under 0.56. A 0 and a 1 are left to
# the text reader: a percussion clef matches a 0 and a stem a 1.
FONT_DIGIT_MIN = 0.6
FONT_DIGIT_LEAD = 0.05
_font_shapes: list | None = None


def _font_digit(blob) -> tuple[int | None, bool]:
    """The digit a printed time-signature digit is in an engraved font
    (`time_digit_shapes`), or None, and whether it leads the next best
    digit clearly. tesseract is trained on text: it reads a music font's
    6 as a 5 or as nothing, and its 3 as a 7. When only a 0 or a 1 comes
    close the lead is not clear (a 6 and a 9 are a 0 with a tail)."""
    import numpy as np
    global _font_shapes
    if _font_shapes is None:
        from app.time_digit_shapes import SHAPES
        _font_shapes = [(d, np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))
                         .reshape(24, 16).astype(bool)) for d, h in SHAPES]
    shape = _digit_shape(blob)
    best: dict[int, float] = {}
    for digit, known in _font_shapes:
        overlap = (shape & known).sum() / max((shape | known).sum(), 1)
        best[digit] = max(best.get(digit, 0.0), float(overlap))
    (digit, score), (rival, second) = sorted(best.items(), key=lambda kv: -kv[1])[:2]
    if score < FONT_DIGIT_MIN or digit in (0, 1):
        return None, False
    if score - second >= FONT_DIGIT_LEAD:
        return digit, True
    return (digit if rival in (0, 1) else None), False


def _read_digit(blob) -> set[int]:
    """A clear font match is the digit; else what tesseract reads; else a
    font match only a 0 or a 1 rivals."""
    digit, clear = _font_digit(blob)
    if clear:
        return {digit}
    return _ocr_digit(blob) or ({digit} if digit is not None else set())


def _read_signatures(ink_rows) -> list[list]:
    """Digits read in each signature found (`_signature_ink`): per system,
    per stack, None or one (upper digits, lower digits) per staff.

    A piece prints a digit the same way every time. tesseract reads one
    print of it and not another (this handwritten 8 under a 7 or a 6,
    almost never), so a digit read as nothing takes the reading of the
    glyphs that look the same elsewhere in the piece, when those that were
    read all agree."""
    glyphs = [g for row in ink_rows for found in row if found
              for up, low, _ in found for g in (up, low)]
    reads = [_read_digit(g) for g in glyphs]
    filled = []
    for g, read in zip(glyphs, reads):
        if read:
            filled.append(read)
            continue
        alike = {frozenset(r) for h, r in zip(glyphs, reads)
                 if r and h is not g and _same_digit(g, h)}
        filled.append(set(next(iter(alike))) if len(alike) == 1 else set())
    out, k = [], 0
    for row in ink_rows:
        out_row = []
        for found in row:
            if found is None:
                out_row.append(None)
                continue
            out_row.append([(filled[k + 2 * n], filled[k + 2 * n + 1])
                            for n in range(len(found))])
            k += 2 * len(found)
        out.append(out_row)
    return out


def _signature_ink(omr_path: Path) -> list[list[list | None]]:
    """Per system, per stack: one (upper ink, lower ink, (first column,
    last column)) per staff for a time signature that opens the stack on
    every staff, else None."""
    import io
    import numpy as np
    from PIL import Image
    out = []
    with zipfile.ZipFile(omr_path) as z:
        for name in _sheet_names(z):
            root = ET.fromstring(z.read(f"{name}/{name}.xml").decode("utf-8", "replace"))
            interline = root.find("scale/interline")
            il = float(interline.get("main")) if interline is not None else 0.0
            ink = None
            for system in root.iter("system"):
                staves = [st for st in system.iter("staff")
                          if len(st.findall("lines/line")) >= 5]
                if not staves:
                    continue
                if ink is None:
                    ink = np.asarray(Image.open(io.BytesIO(
                        z.read(f"{name}/BINARY.png"))).convert("L")) < 128
                row = []
                for k, stack in enumerate(system.findall("stack")):
                    x = float(stack.get("left"))
                    found = []
                    for st in staves:
                        header = st.find("header")
                        start = x
                        if k == 0 and header is not None:
                            # after the clef and key: the header ends with
                            # the time signature when Audiveris read one
                            start = float(header.get("stop"))
                            if header.find("time") is not None:
                                start -= 2.6 * il
                        # the lines where the signature stands: on a tilted
                        # scan they sit lower or higher than at the margin
                        from app.ledger_heads import _line_y
                        ys = _line_y(st, start + DIGIT_W_IL[1] * il / 2)
                        found.append(_signature_at(ink, start, ys, il, span=True)
                                     if il else None)
                    row.append(found if all(found) else None)
                out.append(row)
    return out


def _measure_length(measure, divisions: int) -> Fraction:
    """How long the measure's notes run, in whole notes: the furthest any
    voice reaches."""
    pos = reach = 0
    for child in measure:
        if child.tag == "note":
            if child.find("grace") is not None or child.find("chord") is not None:
                continue
            pos += int(child.findtext("duration") or 0)
        elif child.tag == "backup":
            pos -= int(child.findtext("duration") or 0)
        elif child.tag == "forward":
            pos += int(child.findtext("duration") or 0)
        reach = max(reach, pos)
    return Fraction(reach, 4 * divisions)


def _rest_only(measure) -> bool:
    notes = measure.findall("note")
    return bool(notes) and all(n.find("rest") is not None for n in notes)


def _meter(lengths: list[Fraction], staves: list[tuple[set, set]]
           ) -> tuple[int, int] | None:
    """The meter a signature prints. `lengths` are the bars it governs
    (bars of rest only left out: a whole-bar rest fits any meter),
    `staves` the digits read on each staff.

    Confirmed by the bars: a length some of the bars hold that, counted in
    a beat the lower digit gives (4 or 8 when unread), is the upper digit.
    In this handwritten font tesseract reads a 7 as 1, so a 1 stands for
    either. Of several such lengths the one more bars hold wins; a tie is
    no answer.

    Or by the digits alone, when the bars are too few or misread to
    confirm: two staves or more, every digit read is the same upper and
    the same lower one (not a 1, which may be a 7), and at most one digit
    of all of them went unread - the page saying it on each staff."""
    upper = set().union(*(u for u, _ in staves))
    lower = set().union(*(l for _, l in staves)) & set(DENOMINATORS)
    if 1 in upper:
        upper |= {7}
    support: dict[tuple[int, int], int] = {}
    if upper:
        for length in set(lengths):
            for beat_type in sorted(lower) or (4, 8):
                count = length * beat_type
                if count.denominator == 1 and int(count) in upper:
                    support[(int(count), beat_type)] = lengths.count(length)
    if support:
        best = max(support.values())
        winners = [m for m, n in support.items() if n == best]
        if len(winners) == 1:
            return winners[0]
        return None
    if len(staves) < 2:
        return None
    ups = set().union(*(u for u, _ in staves))
    lows = set().union(*(l for _, l in staves))
    read = sum(bool(u) for u, _ in staves) + sum(bool(l) for _, l in staves)
    if (len(ups) == 1 and len(lows) == 1 and 1 not in ups and lows <= set(DENOMINATORS)
            and read >= 2 * len(staves) - 1):
        return next(iter(ups)), next(iter(lows))
    return None


def _meters_in_force(measures) -> list[tuple[int, int, int]]:
    """(divisions, beats, beat-type) in force at each measure."""
    divisions, beats, beat_type = 1, 4, 4
    out = []
    for m in measures:
        for attrs in m.findall("attributes"):
            # Audiveris writes <divisions>0 on a page it read no rhythm in
            divisions = int(attrs.findtext("divisions") or 0) or divisions
            t = attrs.find("time")
            if t is not None and (t.findtext("beats") or "").isdigit():
                beats, beat_type = int(t.findtext("beats")), int(t.findtext("beat-type"))
        out.append((divisions, beats, beat_type))
    return out


def _set_time(measure, beats: int, beat_type: int) -> None:
    attrs = measure.find("attributes")
    if attrs is None:
        attrs = ET.Element("attributes")
        measure.insert(0, attrs)
    for other in measure.findall("attributes"):
        for t in other.findall("time"):
            other.remove(t)
    time = ET.Element("time")
    ET.SubElement(time, "beats").text = str(beats)
    ET.SubElement(time, "beat-type").text = str(beat_type)
    # MusicXML order: divisions, key, time, then staves and clefs
    at = sum(1 for c in attrs if c.tag in ("footnote", "level", "divisions", "key"))
    attrs.insert(at, time)


def _stack_bars(systems, measures) -> list[list[tuple[int, int]]]:
    """Per system, per stack: (index of the measure the stack opens, the
    measures it holds). A multirest the export wrote out bar by bar holds
    its count; a CAUTIONARY stack holds none and opens the next bar."""
    out, index = [], 0
    for sy, line in zip(systems, _lines(measures)):
        row = []
        for group in _stack_measures(sy, line):
            row.append((index, len(group)))
            index += len(group)
        out.append(row)
    return out


def _signature_starts(systems, found, measures) -> dict[int, list[tuple[set, set]]]:
    """Measure index each signature found opens, with its per-staff
    digits. A courtesy signature after a system's last barline opens the
    next system's first bar, and the reprint there (if any) adds its
    readings."""
    starts: dict[int, list[tuple[set, set]]] = {}
    for bars, row in zip(_stack_bars(systems, measures), found):
        for (index, _), reading in zip(bars, row):
            if reading is not None:
                starts.setdefault(index, []).extend(reading)
    return starts


def _onsets(measure):
    """(element, onset in divisions) for every note, in file order."""
    now = last = 0
    for el in measure:
        if el.tag == "note":
            if el.find("chord") is None:
                last = now
                if el.find("grace") is None:
                    now += int(el.findtext("duration") or 0)
            yield el, last
        elif el.tag == "backup":
            now -= int(el.findtext("duration") or 0)
        elif el.tag == "forward":
            now += int(el.findtext("duration") or 0)


def _drop_signature_heads(systems, ink_rows, read_rows, measures) -> int:
    """Take out the notes Audiveris read in a time signature's digits.

    A mid-piece signature Audiveris does not recognise is two round
    glyphs filling the staff, and it reads their loops as void heads: a
    half-note chord at the bar's start on every staff, that the page does
    not have. A note is one of them when its head (the export's default-x,
    tenths from the bar's left) starts inside the columns of the signature
    found on its staff, and every note of its chord does; the chord opens
    its voice. Its time is taken off the voice (the backup after it).
    Only on a system of two staves or more, where every staff's lower
    digit reads as a denominator and some staff's upper digit reads: on
    one staff an accidental and a head can pass for a signature's ink. Returns notes taken out."""
    dropped = 0
    for sy, bars, row, read_row in zip(systems, _stack_bars(systems, measures),
                                       ink_rows, read_rows):
        il = sy["interline"]
        for (left, _, special), (index, _), found, read in zip(sy["stacks"], bars,
                                                               row, read_row):
            if special == "CAUTIONARY":
                continue
            digits = (found is not None and read is not None and len(found) >= 2
                      and all(low & set(DENOMINATORS) for _, low in read)
                      and any(up for up, _ in read))
            if digits and index < len(measures) and il:
                dropped += _drop_heads_in(measures[index], left, [f[2] for f in found], il)
    return dropped


def _drop_heads_in(measure, left: float, spans: list[tuple[float, float]], il: float) -> int:
    def inside(note) -> bool:
        try:
            staff = int(note.findtext("staff") or 1)
            x = left + float(note.get("default-x")) * il / 10
        except (TypeError, ValueError):
            return False
        if not 1 <= staff <= len(spans) or note.find("pitch") is None:
            return False
        first, last = spans[staff - 1]
        return first - 0.5 * il <= x <= last

    onsets = list(_onsets(measure))
    groups: list[list] = []
    for note, onset in onsets:
        if note.find("chord") is None:
            groups.append([(note, onset)])
        elif groups:
            groups[-1].append((note, onset))
    dropped = 0
    for group in groups:
        head, onset = group[0]
        if onset != 0 or head.find("grace") is not None:
            continue
        if not all(inside(n) for n, _ in group):
            continue
        duration = int(head.findtext("duration") or 0)
        children = list(measure)
        after = children[children.index(group[-1][0]) + 1:]
        for n, _ in group:
            measure.remove(n)
            dropped += 1
        for el in after:
            if el.tag == "note" and el.find("chord") is None:
                continue
            if el.tag == "backup":
                left_over = int(el.findtext("duration") or 0) - duration
                if left_over > 0:
                    el.find("duration").text = str(left_over)
                else:
                    measure.remove(el)
                break
    return dropped


def _fit_rest(measure, meter: tuple[int, int, int]) -> None:
    """A bar of rest only fills the meter now in force: each staff's one
    rest lasts the whole bar."""
    divisions, beats, beat_type = meter
    duration = str(int(Fraction(4 * divisions * beats, beat_type)))
    staves = [n.findtext("staff") for n in measure.findall("note")]
    if len(staves) != len(set(staves)):
        return
    for child in measure:
        if child.tag in ("note", "backup"):
            child.find("duration").text = duration


def repair_times(omr_path: Path, result_path: Path) -> int:
    """Write the meter changes the page prints and the export lost. A time
    signature is found in the ink at a stack's start, on every staff of
    the system, and its digits read; the meter goes in only when the bars
    up to the next signature hold it (`_meter`). Needs the export's shape
    (one measure per stack, a multirest written out or not). Returns the
    meters written."""
    systems = page_systems(omr_path)
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None:
        return 0
    measures = part.findall("measure")
    if not _shape_matches(systems, _lines(measures), written_out=True):
        return 0
    ink = _signature_ink(omr_path)
    read = _read_signatures(ink)
    dropped = _drop_signature_heads(systems, ink, read, measures)
    starts = _signature_starts(systems, read, measures)
    in_force = _meters_in_force(measures)
    order = sorted(i for i in starts if i < len(measures))
    written = 0
    for n, i in enumerate(order):
        stop = order[n + 1] if n + 1 < len(order) else len(measures)
        lengths = [_measure_length(measures[j], in_force[j][0]) for j in range(i, stop)
                   if not _rest_only(measures[j])]
        meter = _meter(lengths, starts[i])
        if meter is None or in_force[i][1:] == meter:
            continue
        _set_time(measures[i], *meter)
        in_force = _meters_in_force(measures)
        for j in range(i, stop):
            if _rest_only(measures[j]):
                _fit_rest(measures[j], in_force[j])
        written += 1
    if written or dropped:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


def write_out_repeat_bars(result_path: Path) -> int:
    """A run of one-bar repeat signs in a grand staff becomes plain bars.

    Audiveris writes the repeated bar out in full under a <measure-repeat>.
    No renderer draws that well for two staves. Verovio, which the app's
    viewer uses, takes the sign for the whole part: with anything on the
    other staff it squeezes every bar of the run into a strip a few points
    wide, and with nothing there it draws the sign on the upper staff
    whichever staff it was printed on. MuseScore draws the sign across the
    notes. So the sign goes and the notes, which say the same thing, stay.
    A bar of the run the export left without notes takes the notes of the
    bar before it. Parts with one staff keep their signs: there both
    renderers draw them. Returns the runs written out."""
    tree = ET.parse(result_path)
    done = 0
    for part in tree.getroot().findall("part"):
        if not any((a.findtext("staves") or "").strip() == "2" for a in part.iter("attributes")):
            continue
        measures = part.findall("measure")

        def signs(m, kind):
            return [(a, st) for a in m.findall("attributes")
                    for st in a.findall("measure-style")
                    for r in st.findall("measure-repeat") if r.get("type") == kind]

        def sounding(m) -> bool:
            return any(n.find("rest") is None for n in m.findall("note"))

        def take_out(m, kind):
            for attributes, st in signs(m, kind):
                attributes.remove(st)
                if not len(attributes):
                    m.remove(attributes)

        i = 0
        while i < len(measures):
            if not signs(measures[i], "start"):
                i += 1
                continue
            j = next((k for k in range(i + 1, len(measures))
                      if signs(measures[k], "stop")), len(measures))
            for k in range(i, j):
                if sounding(measures[k]) or k == 0 or not sounding(measures[k - 1]):
                    continue
                for old in [e for e in measures[k] if e.tag in ("note", "backup", "forward")]:
                    measures[k].remove(old)
                for e in measures[k - 1]:
                    if e.tag in ("note", "backup", "forward"):
                        measures[k].append(copy.deepcopy(e))
            take_out(measures[i], "start")
            if j < len(measures):
                take_out(measures[j], "stop")
            done += 1
            i = j
    if done:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return done


def drop_doubled_bar_rests(result_path: Path) -> int:
    """Take out a whole-bar rest that repeats the one just before it.

    Where a staff of a grand staff holds a one-bar repeat sign (simile),
    Audiveris writes the other staff's whole-bar rest twice in a row, in
    the same voice with no backup between, around the <measure-repeat> it
    opens: that staff then runs two bars long. The second rest goes; the
    attributes between them stay. Returns rests taken out."""
    tree = ET.parse(result_path)
    removed = 0
    for measure in tree.getroot().iter("measure"):
        before = None
        for el in list(measure):
            if el.tag == "note":
                rest = el.find("rest")
                key = ((el.findtext("staff") or "1").strip(), (el.findtext("voice") or "1").strip())
                whole = rest is not None and rest.get("measure") == "yes" \
                    and el.find("chord") is None
                if whole and before == key:
                    measure.remove(el)
                    removed += 1
                    continue
                before = key if whole else None
            elif el.tag in ("backup", "forward"):
                before = None
    if removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return removed
