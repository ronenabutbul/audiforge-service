"""Voices that start at the wrong time in their bar, put back by where
their notes are printed.

Notes printed one above the other sound together, and a note printed to
the right of another sounds after it. Audiveris sometimes gives a voice
a start that breaks this: in a bar whose time signature it read as two
half notes, it lines up every voice behind those false notes, and once
they are taken out (`grand_staff._drop_signature_heads`) one voice starts
a beat early and another a beat late.

`retime_voices` moves whole voices (each block of the bar between two
backups) in time, never a note within its voice, and only when exactly
one smallest set of moves makes every note agree with the print and keeps
every voice inside the bar.
"""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

from app.cross_staff import _bar_length, _duration, _meters

# Notes this close (tenths, the export's default-x) are in one column.
SAME_COLUMN = 5
# A note this far right of another (tenths) sounds after it. In between
# (a second's head pushed aside, an accidental's room) nothing is said.
LATER = 15
# Give up on a bar with more shift combinations than this.
MAX_COMBINATIONS = 4096


def _blocks(measure) -> list[list]:
    """The measure's children cut at each backup, backups left out."""
    out: list[list] = [[]]
    for el in measure:
        if el.tag == "backup":
            out.append([])
        else:
            out[-1].append(el)
    return out


def _block_times(block, start: int):
    """(note, onset) of the block's notes, and the block's end."""
    now, last, notes = start, start, []
    for el in block:
        if el.tag == "note":
            if el.find("grace") is not None:
                continue
            if el.find("chord") is not None:
                notes.append((el, last))
                continue
            notes.append((el, now))
            last = now
            now += _duration(el)
        elif el.tag == "forward":
            now += _duration(el)
    return notes, now


def _points(notes) -> list[tuple[float, int]]:
    out = []
    for el, onset in notes:
        if el.find("pitch") is None and el.find("unpitched") is None:
            continue
        x = el.get("default-x")
        if x is None:
            continue
        try:
            out.append((float(x), onset))
        except ValueError:
            continue
    return out


def _agree(a: list[tuple[float, int]], sa: int, b: list[tuple[float, int]], sb: int) -> bool:
    for x1, t1 in a:
        t1 += sa
        for x2, t2 in b:
            t2 += sb
            if abs(x1 - x2) <= SAME_COLUMN and t1 != t2:
                return False
            if x2 > x1 + LATER and t2 <= t1:
                return False
            if x1 > x2 + LATER and t1 <= t2:
                return False
    return True


def _solve(points: list[list], spans: list[tuple[int, int]], bar: int) -> list[int] | None:
    """The one smallest set of block shifts under which every pair of
    blocks agrees with the print, or None."""
    n = len(points)
    candidates = []
    for i in range(n):
        start, end = spans[i]
        if not points[i]:
            candidates.append([0])     # nothing printed to place it by
            continue
        shifts = {0}
        for j in range(n):
            if j == i:
                continue
            for _, t_other in points[j]:
                for _, t_own in points[i]:
                    shifts.add(t_other - t_own)
            shifts.add(spans[j][1] - start)
        shifts = sorted(s for s in shifts if start + s >= 0 and end + s <= bar)
        if not shifts:
            return None
        candidates.append(shifts)
    total = 1
    for c in candidates:
        total *= len(c)
    if total > MAX_COMBINATIONS:
        return None
    best: list[list[int]] = []
    best_moves = n + 1
    for combo in itertools.product(*candidates):
        moves = sum(1 for s in combo if s)
        if moves > best_moves:
            continue
        if all(_agree(points[i], combo[i], points[j], combo[j])
               for i in range(n) for j in range(i + 1, n)):
            if moves < best_moves:
                best, best_moves = [list(combo)], moves
            else:
                best.append(list(combo))
    if len(best) != 1 or not best_moves:
        return None
    return best[0]


def _rebuild(measure, blocks: list[list], starts: list[int], shifts: list[int]) -> None:
    for el in list(measure):
        measure.remove(el)
    pos = 0
    for block, start, shift in zip(blocks, starts, shifts):
        target = start + shift
        # a block opens with its non-timed children (attributes, print,
        # directions); the move goes in before its first timed one
        first = next((i for i, el in enumerate(block) if el.tag in ("note", "forward")),
                     len(block))
        for el in block[:first]:
            measure.append(el)
        if target < pos:
            step = ET.SubElement(measure, "backup")
            ET.SubElement(step, "duration").text = str(pos - target)
        elif target > pos:
            step = ET.SubElement(measure, "forward")
            ET.SubElement(step, "duration").text = str(target - pos)
        for el in block[first:]:
            measure.append(el)
        _, end = _block_times(block[first:], target)
        pos = end


def retime_voices(result_path: Path) -> int:
    """Move the voices of a bar whose notes' times disagree with where they
    are printed (`_solve`). Bars whose notes carry no printed place (no
    default-x) are not touched. Returns voices moved."""
    tree = ET.parse(result_path)
    root = tree.getroot()
    moved = 0
    for part in root.findall("part"):
        meters = _meters(part)
        for measure in part.findall("measure"):
            bar = _bar_length(meters[id(measure)])
            if bar.denominator != 1:
                continue
            blocks = _blocks(measure)
            if len(blocks) < 2:
                continue
            starts = _starts(measure)
            for i, block in enumerate(blocks):
                # a forward the block opens with is where it starts
                while True:
                    first = next((el for el in block if el.tag in ("note", "forward")), None)
                    if first is None or first.tag != "forward":
                        break
                    starts[i] += _duration(first)
                    block.remove(first)
            timed = [_block_times(b, s) for s, b in zip(starts, blocks)]
            if any(len({(n.findtext("voice") or "1").strip() for n, _ in notes}) > 1
                   for notes, _ in timed):
                continue          # a block holding two voices: not read here
            spans = [(s, end) for s, (_, end) in zip(starts, timed)]
            points = [_points(notes) for notes, _ in timed]
            if sum(1 for p in points if p) < 2:
                continue
            if all(_agree(points[i], 0, points[j], 0)
                   for i in range(len(blocks)) for j in range(i + 1, len(blocks))):
                continue
            shifts = _solve(points, spans, int(bar))
            if shifts is None:
                continue
            _rebuild(measure, blocks, starts, shifts)
            moved += sum(1 for s in shifts if s)
    if moved:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return moved


def _starts(measure) -> list[int]:
    """The time each block between backups starts at."""
    out, now = [0], 0
    for el in measure:
        if el.tag == "note" and el.find("chord") is None and el.find("grace") is None:
            now += _duration(el)
        elif el.tag == "forward":
            now += _duration(el)
        elif el.tag == "backup":
            now -= _duration(el)
            out.append(now)
    return out
