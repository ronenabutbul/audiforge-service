"""Void heads on ledger lines that Audiveris holds no head for.

A half or whole note printed far below (or above) a staff hangs on a ladder
of ledger lines. When Audiveris misses the ledgers it misses the head too,
and the bar's staff is exported empty. The head is read here from the
sheet's ink: a closed hole of head size whose ladder of ledgers runs from
the staff to it, its pitch from where it sits on that ladder, its value
from its stem (a half note) or the lack of one (a whole note), and its
accidental from the glyph printed next to it.

- `find_ledger_heads`: the heads of one bar on one staff, from the ink.
- `write_ledger_heads`: write them into a staff the result leaves empty in
  that bar, only when they are one voice exactly as long as the bar.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from app.cross_staff import (_STEPS, _bottom_line, _clefs_by_measure, _fifths_by_measure,
                             _key_alter,
                             _meters, _bar_length, _note_staff, _paired_systems,
                             _ProjectSystem, _duration)

# A head's hole (the white inside a void head), in interlines. On a line,
# the line cuts it in two halves that are joined again.
HOLE_W_IL = (0.4, 1.05)
HOLE_H_IL = (0.12, 0.95)
HEAD_H_IL = (0.3, 0.95)
# A ledger line: a horizontal run of ink this long (interlines). Longer is
# a pedal line, a beam, an 8va bracket.
LEDGER_LEN_IL = (1.2, 4.5)
# A head sits at most this many steps (half spaces) off its staff.
MAX_STEPS = 12
# A stem runs at least this far (interlines) from the head.
STEM_MIN_IL = 2.5
# An accidental: tall and narrow, next to the head.
ACC_H_IL = (1.6, 4.6)
ACC_W_IL = (0.35, 1.25)
ACC_GAP_IL = 1.8
# Nothing else printed this far right of an accidental read as belonging to
# the head on its left.
ORPHAN_CLEAR_IL = 2.5


@dataclass
class LedgerHead:
    cx: float
    cy: float
    staff: int          # 1-based staff of the system
    steps: int          # half spaces from the bottom line, positive downward
    stem: bool
    alter: int | None   # printed accidental, None when none is printed
    alter_side: str     # "left", "right" or ""
    box: tuple[int, int, int, int]
    alone: bool = True  # no other head on its stem or next to it


def _staff_lines(ps: _ProjectSystem) -> list[list[float]]:
    """The five line heights of each staff of the system (y at the staff's
    middle: the lines here are level)."""
    out = []
    for st in ps.system.iter("staff"):
        lines = st.find("lines")
        if lines is None:
            continue
        ys = []
        for line in lines.findall("line"):
            pts = [float(p.get("y")) for p in line.findall("point")]
            if pts:
                ys.append(sum(pts) / len(pts))
        out.append(ys)
    return out


def _long_runs(mask, length: int):
    """Pixels of `mask` in horizontal runs at least `length` long."""
    import numpy as np
    out = np.zeros_like(mask)
    for y in range(mask.shape[0]):
        row = mask[y]
        if not row.any():
            continue
        padded = np.concatenate(([0], row.astype(np.int8), [0]))
        diff = np.diff(padded)
        starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
        for a, b in zip(starts, ends):
            if b - a >= length:
                out[y, a:b] = True
    return out


def _ledger_spans(ink, y: float, x0: int, x1: int, il: float, sp: float):
    """(left, right) of every ledger-sized horizontal run of ink on the
    line row at height `y` between x0 and x1."""
    import numpy as np
    y0, y1 = int(round(y - 0.35 * sp)), int(round(y + 0.35 * sp)) + 1
    band = ink[max(y0, 0):y1, x0:x1]
    if not band.size:
        return []
    runs = _long_runs(band, int(LEDGER_LEN_IL[0] * il)).any(axis=0)
    padded = np.concatenate(([0], runs.astype(np.int8), [0]))
    diff = np.diff(padded)
    out = []
    for a, b in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
        if b - a <= LEDGER_LEN_IL[1] * il:
            out.append((x0 + a, x0 + b))
    return out


def _boxed(ink, y: float, a: int, b: int, sp: float) -> bool:
    """Upright ink at both ends of a line run, as at a box's corners (a
    rehearsal letter's frame): the run is a box side, not a ledger."""
    def upright(x: int) -> bool:
        for dx in range(-2, 3):
            col = x + dx
            if not 0 <= col < ink.shape[1]:
                continue
            for direction in (-1, 1):
                y0 = int(y + direction * 0.4 * sp)
                y1 = int(y + direction * 1.2 * sp)
                lo, hi = sorted((y0, y1))
                if lo >= 0 and hi < ink.shape[0] and ink[lo:hi, col].all():
                    return True
        return False
    return upright(a + 1) and upright(b - 2)


def _holes(ink, x0: int, x1: int, y0: int, y1: int, il: float):
    """Head-sized holes in the window: (cx, cy, top, bottom, left, right),
    a hole cut in two by a line joined back into one."""
    import cv2
    import numpy as np
    win = ink[max(y0, 0):y1, max(x0, 0):x1]
    if not win.size:
        return []
    white = (~win).astype(np.uint8)
    flood = np.pad(white, 1, constant_values=1)
    cv2.floodFill(flood, None, (0, 0), 0)
    closed = flood[1:-1, 1:-1]
    n, _, stats, cents = cv2.connectedComponentsWithStats(closed, connectivity=4)
    parts = []
    for (hx, hy, w, h, area), (cx, cy) in zip(stats[1:], cents[1:]):
        if HOLE_W_IL[0] * il <= w <= HOLE_W_IL[1] * il and h <= HOLE_H_IL[1] * il \
                and area >= 0.3 * w * h:
            parts.append([cx, cy, area, hy, hy + h, hx, hx + w])
    parts.sort(key=lambda p: p[3])
    heads: list[list[float]] = []
    for p in parts:
        for m in heads:
            if abs(m[0] - p[0]) < 0.35 * il and p[3] - m[4] < 0.4 * il:
                total = m[2] + p[2]
                m[0] = (m[0] * m[2] + p[0] * p[2]) / total
                m[2] = total
                m[4] = p[4]
                m[5], m[6] = min(m[5], p[5]), max(m[6], p[6])
                break
        else:
            heads.append(list(p))
    out = []
    for cx, _cy, _a, top, bot, left, right in heads:
        if not HEAD_H_IL[0] * il <= bot - top <= HEAD_H_IL[1] * il:
            continue
        ox, oy = max(x0, 0), max(y0, 0)
        out.append((ox + cx, oy + (top + bot) / 2, oy + top, oy + bot, ox + left, ox + right))
    return out


def _stem(ink, cx: float, cy: float, half_w: float, il: float, up: bool) -> bool:
    """A thin upright run of ink at least STEM_MIN_IL long leaving the head
    at its right side upward or its left side downward."""
    xs = range(int(cx + 0.5 * half_w), int(cx + half_w + 0.35 * il) + 1) if up else \
        range(int(cx - half_w - 0.35 * il), int(cx - 0.5 * half_w) + 1)
    need = int(STEM_MIN_IL * il)
    h = ink.shape[0]
    for x in xs:
        if not 0 <= x < ink.shape[1]:
            continue
        y = int(cy)
        run = 0
        while 0 <= y < h and ink[y, x]:
            run += 1
            y += -1 if up else 1
        if run >= need:
            return True
    return False


def _classify(comp, il: float, sp: float, cy_rel: float) -> int | None:
    """Alter of an accidental glyph (bool mask cropped to its box), or None
    when it is not one. `cy_rel` is the head's height in the crop: the
    glyph's hole (a flat's bowl, a natural's or a sharp's box) sits on it."""
    import cv2
    import numpy as np
    h, w = comp.shape
    white = (~comp).astype(np.uint8)
    flood = np.pad(white, 1, constant_values=1)
    cv2.floodFill(flood, None, (0, 0), 0)
    n, _, stats, cents = cv2.connectedComponentsWithStats(flood[1:-1, 1:-1], connectivity=4)
    holes = [(c, s) for c, s in zip(cents[1:], stats[1:]) if s[4] >= 4]
    if len(holes) != 1:
        return None
    (hx, hy), _ = holes[0]
    if abs(hy - cy_rel) > 0.6 * sp:
        return None
    rel = hy / h

    def strokes(rows) -> set[int]:
        """How many separate runs of ink the rows hold."""
        counts = set()
        for row in rows:
            padded = np.concatenate(([0], row.astype(np.int8), [0]))
            counts.add(int(np.count_nonzero(np.diff(padded) == 1)))
        return counts

    def side(rows) -> float:
        """Middle of the rows' ink, 0 at the glyph's left, 1 at its right."""
        cols = np.flatnonzero(rows.any(axis=0))
        return (cols.min() + cols.max()) / 2 / w if cols.size else 0.5

    top, bottom = comp[: max(int(0.2 * h), 1)], comp[int(0.85 * h):]
    if strokes(top) == {2} and strokes(bottom) == {2} and 0.3 <= rel <= 0.7:
        return 1          # sharp: two strokes through, the box in the middle
    if strokes(top) != {1} or strokes(bottom) != {1}:
        return None
    if rel >= 0.55 and side(top) < 0.5 and side(bottom) < 0.5:
        return -1         # flat: one stroke at the left, the bowl low on it
    if 0.3 <= rel < 0.7 and side(top) < 0.5 <= side(bottom):
        return 0          # natural: stroke up at the left, down at the right
    return None


def _accidental(ink, head, il: float, sp: float, side: str):
    """(alter, found) for the glyph next to a head on `side`: (None, False)
    when nothing accidental-sized is there, (None, True) when something is
    and it reads as no accidental (the bar is then not written)."""
    import cv2
    import numpy as np
    cx, cy, top, bot, left, right = head
    half = 0.75 * il
    if side == "left":
        x0, x1 = int(cx - half - ACC_GAP_IL * il - ACC_W_IL[1] * il), int(cx - 0.55 * half)
    else:
        x0, x1 = int(cx + 0.55 * half), int(cx + half + ACC_GAP_IL * il + ACC_W_IL[1] * il)
    # a flat's stroke rises above the head, a natural's tail hangs below it
    y0, y1 = max(int(cy - 2.6 * il), 0), int(cy + 2.6 * il)
    x0 = max(x0, 0)
    # ledger lines are taken out over a wider strip, so a ledger's end
    # inside the window goes too
    sx0 = max(int(cx - 5 * il), 0)
    strip = ink[y0:y1, sx0:int(cx + 5 * il)]
    clean = strip & ~_long_runs(strip, int(1.2 * il))
    win = clean[:, x0 - sx0:x1 - sx0]
    if not win.size:
        return None, False
    n, labels, stats, _ = cv2.connectedComponentsWithStats(win.astype(np.uint8), connectivity=8)
    for i, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        if not (ACC_H_IL[0] * il <= h <= ACC_H_IL[1] * il and ACC_W_IL[0] * il <= w <= ACC_W_IL[1] * il):
            continue
        if y == 0 or y + h >= win.shape[0]:
            continue      # runs on out of the window: a stem, a barline
        if (side == "left" and x == 0) or (side == "right" and x + w >= win.shape[1]):
            continue      # cut by the far edge: something else's
        gx0, gx1 = max(x0, 0) + x, max(x0, 0) + x + w
        if side == "left" and not cx - half - ACC_GAP_IL * il <= gx1 <= cx:
            continue
        if side == "right" and not cx <= gx0 <= cx + half + ACC_GAP_IL * il:
            continue
        comp = labels[y:y + h, x:x + w] == i
        alter = _classify(comp, il, sp, cy - (max(y0, 0) + y))
        if alter is None:
            return None, True
        if side == "right":
            # an accidental belongs to the head on its right; one with
            # nothing printed right of it is the head's on its left
            rx0, rx1 = gx1 + 1, int(gx1 + ORPHAN_CLEAR_IL * il)
            ry0, ry1 = int(cy - 1.2 * il), int(cy + 1.2 * il)
            after = ink[max(ry0, 0):ry1, max(rx0, 0):rx1].copy()
            after &= ~_long_runs(after, int(1.2 * il))
            if after.any():
                return None, True
        return alter, True
    return None, False


def _alone(ink, head, il: float) -> bool:
    """No other head-sized blob of ink above or below the head within
    four interlines (an octave and more), in its column: the head is not one
    note of a chord."""
    import cv2
    import numpy as np
    cx, cy = head[0], head[1]
    x0, x1 = max(int(cx - 5 * il), 0), int(cx + 5 * il)
    y0, y1 = max(int(cy - 4.5 * il), 0), int(cy + 4.5 * il)
    win = ink[y0:y1, x0:x1].astype(np.uint8)
    # holes filled (a void head becomes solid), then everything thinner
    # than a head goes: lines, ledgers, stems
    white = (1 - win).astype(np.uint8)
    flood = np.pad(white, 1, constant_values=1)
    cv2.floodFill(flood, None, (0, 0), 0)
    m, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(flood[1:-1, 1:-1],
                                                                     connectivity=4)
    solid = win.copy()
    for j, (_x, _y, w, h, area) in enumerate(hole_stats[1:], start=1):
        # a head's hole (a wide one where a line crosses the head) is round;
        # a box closed by lines, stems and barlines is square
        if w <= 1.4 * il and h <= 1.0 * il and area <= 0.85 * w * h:
            solid[hole_labels == j] = 1
    k = max(int(0.45 * il), 3)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(solid, connectivity=8)
    own = labels[min(int(cy) - y0, labels.shape[0] - 1), min(int(cx) - x0, labels.shape[1] - 1)]
    if own and stats[own][3] > 1.4 * il:
        return False          # heads stacked one on the next, merged in one blob
    for i, ((x, y, w, h, area), (bx, by)) in enumerate(zip(stats[1:], cents[1:]), start=1):
        if i == own:
            continue
        if area < 0.25 * il * il or w < 0.9 * il:
            continue          # smaller than a head: an accidental's bowl, a dot
        gx, gy = x0 + bx, y0 + by
        if abs(gx - cx) <= 0.9 * il and abs(gy - cy) >= 0.4 * il:
            return False      # on the same stem
        if abs(gx - cx) <= 1.6 * il and abs(gy - cy) <= 0.7 * il:
            return False      # a second: the next head pushed aside
    return True


def find_ledger_heads(ink, ps: _ProjectSystem, k: int, staff: int,
                      lines: list[list[float]] | None = None) -> list[LedgerHead] | None:
    """The void heads of project bar `k` that hang on ledger lines off staff
    `staff` (1-based), below its bottom line or above its top line. A head
    is a head-sized hole with ledgers on every line row from the staff to
    it. None when something there reads as a head and cannot be read
    whole (an accidental that is no accidental)."""
    il = ps.il
    lines = lines if lines is not None else _staff_lines(ps)
    if staff > len(lines) or len(lines[staff - 1]) != 5:
        return []
    ys = lines[staff - 1]
    sp = (ys[-1] - ys[0]) / 4
    left, right = ps.stacks[k]
    x0, x1 = int(left + 0.3 * il), int(right - 0.3 * il)
    out: list[LedgerHead] = []
    for below in (True, False):
        edge = ys[-1] if below else ys[0]
        sign = 1 if below else -1
        # the far side of the gap to a neighbouring staff is not this staff's
        neighbour = staff if below else staff - 2
        limit = MAX_STEPS
        if 0 <= neighbour < len(lines) and neighbour != staff - 1:
            other = lines[neighbour][0] if below else lines[neighbour][-1]
            limit = min(limit, int(abs(other - edge) / sp))  # steps to the middle
        ya, yb = (edge + 1.2 * sp, edge + (limit / 2 + 0.6) * sp) if below else \
            (edge - (limit / 2 + 0.6) * sp, edge - 1.2 * sp)
        if yb <= ya:
            continue
        for hole in _holes(ink, x0, x1, int(ya), int(yb), il):
            cx, cy = hole[0], hole[1]
            pos = sign * (cy - edge) / (sp / 2)
            steps = int(round(pos))
            if steps < 2 or abs(pos - steps) > 0.35 or 2 * steps > 2 * limit:
                continue
            rungs = steps // 2
            ladder = []
            for n in range(1, rungs + 1):
                row = edge + sign * n * sp
                rung = next(((a, b) for a, b in _ledger_spans(ink, row, int(cx - 3 * il),
                                                              int(cx + 3 * il), il, sp)
                             if a - 0.2 * il <= cx <= b + 0.2 * il), None)
                if rung is None:
                    break
                ladder.append((row, rung))
            if len(ladder) != rungs or any(_boxed(ink, row, a, b, sp) for row, (a, b) in ladder):
                continue
            half_w = (hole[5] - hole[4]) / 2 + 0.15 * il
            stem = _stem(ink, cx, cy, half_w, il, up=below) or _stem(ink, cx, cy, half_w, il, up=not below)
            alter, side = None, ""
            for s in ("left", "right"):
                a, found = _accidental(ink, hole, il, sp, s)
                if found and a is None:
                    return None
                if found:
                    alter, side = a, s
                    break
            out.append(LedgerHead(cx, cy, staff, steps if below else -steps, stem, alter, side,
                                  (int(cx - il), int(cy - il), int(cx + il), int(cy + il)),
                                  _alone(ink, hole, il)))
    out.sort(key=lambda h: h.cx)
    return out


# --------------------------------------------------------------------------- #
# Writing the heads into a staff the result leaves empty
# --------------------------------------------------------------------------- #

def _pitch(head: LedgerHead, clef: tuple, fifths: int, carried: dict):
    """(step, octave, alter) of a head on `clef`; an accidental carries on
    through the bar on its line or space."""
    bottom = _bottom_line(clef)
    target = bottom - head.steps if head.steps > 0 else bottom + 8 - head.steps
    step, octave = _STEPS[target % 7], target // 7
    if head.alter is not None:
        carried[target] = head.alter
    return step, octave, carried.get(target, _key_alter(fifths, step))


def _read_ink(archive, sheet: str):
    import io

    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(archive.read(f"{sheet}/BINARY.png"))).convert("L")) < 128


def write_ledger_heads(result_path: Path, omr_path: Path | None) -> int:
    """Write the void ledger-line heads Audiveris missed (`find_ledger_heads`)
    into a staff of a grand staff that holds no note in that bar.

    The heads of the bar must be one voice: one head at a place (no chord),
    each a half note (stem) or a whole note (no stem), laid end to end
    exactly as long as the bar's meter. Used only on systems the result and
    the project pair exactly. Returns notes written."""
    if omr_path is None or not Path(omr_path).exists():
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    parts = root.findall("part")
    if len(parts) != 1:
        return 0
    part = parts[0]
    if not any((a.findtext("staves") or "").strip() == "2" for a in part.iter("attributes")):
        return 0
    if not any(n.get("default-x") is not None for n in part.iter("note")):
        return 0              # notes not placed by the Audiveris export: no pairing
    clefs, meters = _clefs_by_measure(part), _meters(part)
    fifths = _fifths_by_measure(part)
    written = 0
    ink_of: dict[str, object] = {}
    with zipfile.ZipFile(omr_path) as archive:
        for measures, ps in _paired_systems(root, Path(omr_path)):
            if len(ps.staff_ids) != 2:
                continue
            lines = None
            for k, measure in enumerate(measures):
                for staff in (1, 2):
                    sounding = [n for n in measure.findall("note")
                                if _note_staff(n) == str(staff) and n.find("rest") is None]
                    if ps.sheet not in ink_of:
                        ink_of[ps.sheet] = _read_ink(archive, ps.sheet)
                    lines = lines or _staff_lines(ps)
                    heads = find_ledger_heads(ink_of[ps.sheet], ps, k, staff, lines)
                    if not heads:
                        continue
                    args = (ps, k, staff, heads, clefs[id(measure)], fifths[id(measure)],
                            meters[id(measure)])
                    if not sounding:
                        written += _write_heads(measure, *args)
                        continue
                    # a staff read in part: every note of it one of the heads
                    if len(sounding) >= len(heads) or not _part_of(sounding, *args):
                        continue
                    draft = copy.deepcopy(measure)
                    if not _clear_staff_run(draft, str(staff)):
                        continue
                    added = _write_heads(draft, *args)
                    if added:
                        for el in list(measure):
                            measure.remove(el)
                        measure.extend(list(draft))
                        written += added - len(sounding)
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


def _write_heads(measure, ps: _ProjectSystem, k: int, staff: int, heads: list[LedgerHead],
                 clefs: dict, fifths: int, meter) -> int:
    clef = clefs.get(str(staff))
    if clef is None:
        return 0
    if not all(h.alone for h in heads):
        return 0              # a chord: the heads on the staff are read elsewhere
    for a, b in zip(heads, heads[1:]):
        if b.cx - a.cx < 1.5 * ps.il:
            return 0          # a chord or a second voice
    divisions = meter[0]
    bar = _bar_length(meter)
    values = [Fraction(2 * divisions) if h.stem else Fraction(4 * divisions) for h in heads]
    if sum(values) != bar or any(v.denominator != 1 for v in values):
        return 0
    staff_rests = [n for n in measure.findall("note") if _note_staff(n) == str(staff)]
    left, tenth = ps.stacks[k][0], ps.il / 10
    insert_at = len(measure)
    for i, el in enumerate(list(measure)):
        if el.tag == "barline" and el.get("location") != "left":
            insert_at = i
            break
    for rest in staff_rests:
        # a whole-bar rest Audiveris wrote for the staff stands for these notes
        if not _drop_rest(measure, rest):
            return 0
        insert_at = min(insert_at, len(measure))
    back = _reach(measure)
    if back:
        timed = [el for el in list(measure)[:insert_at] if el.tag in ("note", "backup", "forward")]
        if timed and timed[-1].tag == "backup":
            # the measure already steps back: step back the rest of the way
            timed[-1].find("duration").text = str(_duration(timed[-1]) + back)
        else:
            step = ET.Element("backup")
            ET.SubElement(step, "duration").text = str(back)
            measure.insert(insert_at, step)
            insert_at += 1
    carried: dict[int, int] = {}
    voice = "5" if staff == 2 else "1"
    for head, value in zip(heads, values):
        step_, octave, alter = _pitch(head, clef, fifths, carried)
        note = ET.Element("note", {"default-x": str(round((head.cx - 0.7 * ps.il - left) / tenth))})
        p = ET.SubElement(note, "pitch")
        ET.SubElement(p, "step").text = step_
        if alter:
            ET.SubElement(p, "alter").text = str(alter)
        ET.SubElement(p, "octave").text = str(octave)
        ET.SubElement(note, "duration").text = str(int(value))
        ET.SubElement(note, "voice").text = voice
        ET.SubElement(note, "type").text = "half" if head.stem else "whole"
        if head.alter is not None:
            ET.SubElement(note, "accidental").text = {-1: "flat", 0: "natural", 1: "sharp"}[head.alter]
        if head.stem:
            ET.SubElement(note, "stem").text = "up" if head.steps > 0 else "down"
        ET.SubElement(note, "staff").text = str(staff)
        measure.insert(insert_at, note)
        insert_at += 1
    return len(heads)


def _part_of(sounding, ps: _ProjectSystem, k: int, staff: int, heads: list[LedgerHead],
             clefs: dict, fifths: int, meter) -> bool:
    """Every note the staff holds is one of the heads: same place (within
    an interline), same pitch, and a plain note (no chord, no grace)."""
    clef = clefs.get(str(staff))
    if clef is None:
        return False
    left, tenth = ps.stacks[k][0], ps.il / 10
    carried: dict[int, int] = {}
    read = []
    for head in heads:
        step, octave, alter = _pitch(head, clef, fifths, carried)
        read.append((head.cx, step, octave, alter or 0))
    for note in sounding:
        if note.find("chord") is not None or note.find("grace") is not None:
            return False
        x = note.get("default-x")
        if x is None or note.find("pitch") is None:
            return False
        try:
            at = left + float(x) * tenth
            alter = int(float(note.findtext("pitch/alter") or 0))
            octave = int(note.findtext("pitch/octave"))
        except (TypeError, ValueError):
            return False
        step = note.findtext("pitch/step")
        if not any(abs(at - (cx - 0.7 * ps.il)) <= ps.il and (step, octave, alter) == (s, o, a)
                   for cx, s, o, a in read):
            return False
    return True


def _clear_staff_run(measure, staff: str) -> bool:
    """Take out the staff's notes when they are the measure's last run:
    after the backup that opens them, nothing timed but this staff's notes
    and backups or forwards. Other children (directions) stay."""
    timed = [el for el in measure if el.tag in ("note", "backup", "forward")]
    first = next((i for i, el in enumerate(timed)
                  if el.tag == "note" and _note_staff(el) == staff), None)
    if first is None:
        return False
    start = first
    while start > 0 and timed[start - 1].tag in ("backup", "forward"):
        start -= 1
    if start == first and first:
        return False          # no backup before the run: it follows another staff's notes
    run = timed[start:]
    if any(el.tag == "note" and (_note_staff(el) != staff or el.find("rest") is not None)
           for el in run):
        return False
    for el in run:
        measure.remove(el)
    return True


def _drop_rest(measure, rest) -> bool:
    """Take out a whole-bar rest (it lasts the bar, or says it does) and
    the time it took from its voice."""
    if rest.find("rest") is None or rest.find("chord") is not None:
        return False
    if rest.find("rest").get("measure") != "yes" and rest.findtext("type") not in ("whole", None):
        return False
    children = list(measure)
    i = children.index(rest)
    duration = _duration(rest)
    measure.remove(rest)
    after = children[i + 1:]
    nxt = next((el for el in after if el.tag in ("note", "backup", "forward")), None)
    if nxt is not None and nxt.tag == "backup":
        left = _duration(nxt) - duration
        if left > 0:
            nxt.find("duration").text = str(left)
        else:
            measure.remove(nxt)
    return True


def _reach(measure) -> int:
    """Where the measure's write position stands at its end."""
    now = 0
    for el in measure:
        if el.tag == "note" and el.find("chord") is None and el.find("grace") is None:
            now += _duration(el)
        elif el.tag == "backup":
            now -= _duration(el)
        elif el.tag == "forward":
            now += _duration(el)
    return now
