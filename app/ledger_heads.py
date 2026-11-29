"""A black head on a ledger line that Audiveris pitched in the space beside it.

Beyond the staff, Audiveris sometimes misses the ledger line a head sits
on (its project holds the ledger before it, not that one) and gives the
head, with a low grade, the pitch of the space next to it: on the bass
staff of Shem Tov Levi bars 58-59, an octave C2 under C3 drawn on the
second ledger line below comes out D2.

The rule is checked against the ink both ways, never by octave guessing:

  - the head's own ink (the rows where ink runs across most of its
    width) is centred within `_ON_LEDGER_IL` of the line one step further
    from the staff than Audiveris put it, and not of the space;
  - at that row a run of ink through the head is a ledger's length and
    clearly longer than the head's own rows just above and below it.

A head with an accidental, or with another head of its chord already on
that step, is left alone. `fix_ledger_heads` then moves the score's note
of that staff, bar, place and pitch one step out.
"""
from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from app import cross_staff as cs


# how far the head's ink centre may sit from the ledger's, in interlines
_ON_LEDGER_IL = 0.2
# how far a ledger runs past the head on each side, at least, in interlines
_LEDGER_PAST_IL = 0.15
# a head row: ink across this share of the head's width (a stem is less)
_HEAD_ROW = 0.4


def _line_y(staff_el, x: float) -> list[float]:
    """Page row of each of the staff's five lines at `x`, top to bottom."""
    out = []
    for line in staff_el.findall("lines/line"):
        pts = sorted((float(p.get("x")), float(p.get("y"))) for p in line.findall("point"))
        y = pts[0][1]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            if xa <= x <= xb and xb > xa:
                y = ya + (yb - ya) * (x - xa) / (xb - xa)
                break
            if x > xb:
                y = yb
        out.append(y)
    return out


def _head_rows(ink, box, il: float) -> tuple[float, float] | None:
    """(top, bottom) page rows of the head's own ink in its box's columns:
    the run of rows with ink across `_HEAD_ROW` of its width that overlaps
    the box most, a row where a ledger crosses counting as head when the
    run goes on past it. None when no run is found."""
    x, y, w, h = box
    x0, x1 = int(x + 0.15 * w), int(x + w - 0.15 * w)
    ya, yb = int(y - 0.8 * il), int(y + h + 0.8 * il)
    if ya < 0 or yb > ink.shape[0] or x0 < 0 or x1 > ink.shape[1] or x1 <= x0:
        return None
    counts = ink[ya:yb, x0:x1].sum(axis=1)
    full = counts >= _HEAD_ROW * (x1 - x0)
    runs, start = [], None
    for r, v in enumerate(list(full) + [False]):
        if v and start is None:
            start = r
        elif not v and start is not None:
            runs.append((ya + start, ya + r - 1))
            start = None
    if not runs:
        return None
    best = max(runs, key=lambda ab: min(ab[1], y + h) - max(ab[0], y))
    return best if min(best[1], y + h) - max(best[0], y) > 0 else None


def _run(ink, r: int, x: int) -> int:
    """Length of the run of ink along row `r` through column `x`."""
    if not 0 <= r < ink.shape[0] or not ink[r, x]:
        return 0
    a = b = x
    while a > 0 and ink[r, a - 1]:
        a -= 1
    while b < ink.shape[1] - 1 and ink[r, b + 1]:
        b += 1
    return b - a + 1


def _ledger_at(ink, box, row: float, il: float, thick: float) -> bool:
    """A ledger line at page row `row` through the head: the run of ink
    along that row through the head's middle is a ledger's length, and
    longer, by `_LEDGER_PAST_IL` on each side, than the head's own rows a
    third of an interline above and below it."""
    x, _y, w, _h = box
    cx = int(x + w / 2)
    line = max((_run(ink, r, cx) for r in range(int(round(row - thick)),
                                                 int(round(row + thick)) + 1)), default=0)
    head = max(_run(ink, int(round(row + d * 0.35 * il)), cx) for d in (-1, 1))
    return line >= 1.5 * il and line >= head + 2 * _LEDGER_PAST_IL * il


def ledger_head_moves(omr_path: Path) -> list[dict]:
    """Every black head beyond the staff that Audiveris pitched in a space
    (odd pitch, |pitch| >= 5) whose ink is centred on a ledger line one
    step further from the staff: {sheet, system_id, stack, staff, head,
    box, pitch, to}. Checked in the ink both ways: the ledger shows past
    the head on both sides at the new step's row, and the head's own ink
    (its rows, top to bottom) is centred within `_ON_LEDGER_IL` of it, not
    of the space Audiveris gave it. A head with an accidental, or in a
    chord with another head on that step, is left alone."""
    from PIL import Image

    out = []
    inks = {}
    for ps in cs._project_systems(omr_path):
        staves = [st for st in ps.system.iter("staff") if st.find("lines") is not None]
        for e in ps.inters.values():
            if e.tag != "head" or e.get("shape") not in ("NOTEHEAD_BLACK", "NOTEHEAD_VOID"):
                continue
            try:
                pitch = int(round(float(e.get("pitch"))))
            except (TypeError, ValueError):
                continue
            if pitch % 2 == 0 or abs(pitch) < 5:
                continue
            box = cs._bounds(e)
            staff = ps.staff_number(e)
            if box is None or staff is None or staff > len(staves):
                continue
            if ps.linked(e.get("id"), "alter-head<"):
                continue
            to = pitch + (1 if pitch > 0 else -1)
            chord = [c.get("id") for c in ps.linked(e.get("id"), "containment<")]
            mates = [h for cid in chord for h in ps.linked(cid, "containment")
                     if h.tag == "head" and h is not e]
            if any(abs(float(h.get("pitch") or 99) - to) < 0.5 for h in mates):
                continue
            if ps.sheet not in inks:
                import io
                with zipfile.ZipFile(omr_path) as z:
                    inks[ps.sheet] = np.asarray(Image.open(io.BytesIO(
                        z.read(f"{ps.sheet}/BINARY.png"))).convert("L")) < 128
            ink = inks[ps.sheet]
            cx = box[0] + box[2] / 2
            lines = _line_y(staves[staff - 1], cx)
            step = (lines[4] - lines[0]) / 8
            il = 2 * step
            mid = lines[2]
            rows = _head_rows(ink, box, il)
            if rows is None:
                continue
            centre = (rows[0] + rows[1]) / 2
            height = rows[1] - rows[0] + 1
            if not 0.7 * il <= height <= 1.4 * il:
                continue
            target = mid + to * step
            if abs(centre - target) > _ON_LEDGER_IL * il:
                continue
            if not _ledger_at(ink, box, target, il, max(1.0, 0.12 * il)):
                continue
            k = next((k for k, (l, r) in enumerate(ps.stacks) if l <= box[0] < r), None)
            if k is None:
                continue
            out.append({"sheet": ps.sheet, "system_id": ps.system.get("id"), "stack": k,
                        "staff": staff, "head": e.get("id"), "box": box, "pitch": pitch,
                        "to": to, "centre": centre, "target": target, "il": il})
    return out


def fix_ledger_heads(result_path: Path, omr_path: Path | None) -> int:
    """Move each head `ledger_head_moves` finds onto its ledger line in an
    Audiveris-based score: the note of that staff in that bar at the
    head's place (default-x) and pitch goes one step further from the
    staff, with the key's alter for its new step. A note that cannot be
    matched to exactly one head, or whose new step carries an accidental
    earlier in the bar, is left alone. Returns notes moved."""
    if omr_path is None:
        return 0
    moves = ledger_head_moves(Path(omr_path))
    if not moves:
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    parts = root.findall("part")
    if len(parts) != 1:
        return 0
    clefs = cs._clefs_by_measure(parts[0])
    fifths_of = cs._fifths_by_measure(parts[0])
    moved = 0
    for measures, ps in cs._paired_systems(root, Path(omr_path)):
        for mv in moves:
            if mv["sheet"] != ps.sheet or mv["system_id"] != ps.system.get("id"):
                continue
            measure = measures[mv["stack"]]
            staff = str(mv["staff"])
            clef = clefs.get(id(measure), {}).get(staff)
            if clef is None:
                continue
            middle = cs._bottom_line(clef) + 4
            old, new = middle - mv["pitch"], middle - mv["to"]
            x = (mv["box"][0] - ps.stacks[mv["stack"]][0]) / (ps.il / 10)
            hits = []
            for n in cs._staff_notes(measure, staff):
                p = n.find("pitch")
                if p is None:
                    continue
                d = cs._diatonic(p.findtext("step"), int(p.findtext("octave")))
                try:
                    nx = float(n.get("default-x"))
                except (TypeError, ValueError):
                    continue
                if d == old and abs(nx - x) <= 5:
                    hits.append(n)
            if len(hits) != 1:
                continue
            note = hits[0]
            step, octave = cs._STEPS[new % 7], new // 7
            if any(n.find("accidental") is not None and n.findtext("pitch/step") == step
                   and n.findtext("pitch/octave") == str(octave)
                   for n in cs._staff_notes(measure, staff)):
                continue
            p = note.find("pitch")
            p.find("step").text = step
            p.find("octave").text = str(octave)
            alter = cs._key_alter(fifths_of.get(id(measure), 0), step)
            a = p.find("alter")
            if alter and a is None:
                a = ET.Element("alter")
                p.insert(1, a)
            if alter:
                a.text = str(alter)
            elif a is not None:
                p.remove(a)
            moved += 1
    if moved:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return moved
