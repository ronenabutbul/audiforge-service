"""Clefs that belong to one staff of a grand staff, read the way the page prints them.

- `drop_misread_baritone_clefs`: an F clef on the middle line (the baritone
  clef) in the middle of a part is a stacked chord or a cluster of whole
  notes that Audiveris matched as a clef. The notes it governed were pitched
  against it, so they are pitched again against the clef really in force.

Each function edits a MusicXML file in place and returns how many things it
changed; a file it cannot use is left as it was.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction
from pathlib import Path

_STEPS = "CDEFGAB"

# The pitch each clef sign names, and its octave: G clef = G4, F clef = F3,
# C clef = C4.
_CLEF_PITCH = {"G": ("G", 4), "F": ("F", 3), "C": ("C", 4)}

_ACCIDENTAL_ALTER = {"sharp": 1, "flat": -1, "natural": 0, "double-sharp": 2,
                     "sharp-sharp": 2, "flat-flat": -2, "double-flat": -2}

# Order of sharps in a key signature; flats run the other way.
_SHARP_ORDER = "FCGDAEB"


def _diatonic(step: str, octave: int) -> int:
    return octave * 7 + _STEPS.index(step)


def _clef_key(clef) -> tuple[str, int, int] | None:
    sign = (clef.findtext("sign") or "").strip()
    if sign not in _CLEF_PITCH:
        return None
    try:
        line = int((clef.findtext("line") or "").strip())
        shift = int((clef.findtext("clef-octave-change") or "0").strip())
    except ValueError:
        return None
    return sign, line, shift


def _bottom_line(clef: tuple[str, int, int]) -> int:
    """Diatonic number of the pitch on the staff's bottom line."""
    sign, line, shift = clef
    step, octave = _CLEF_PITCH[sign]
    return _diatonic(step, octave + shift) - 2 * (line - 1)


def _key_alter(fifths: int, step: str) -> int:
    if fifths > 0:
        return 1 if step in _SHARP_ORDER[:fifths] else 0
    if fifths < 0:
        return -1 if step in _SHARP_ORDER[::-1][:-fifths] else 0
    return 0


def _is_baritone(clef: tuple[str, int, int] | None) -> bool:
    return clef is not None and clef[0] == "F" and clef[1] == 3


def _staff(el) -> str:
    return (el.get("number") or "1").strip()


def _note_staff(note) -> str:
    return (note.findtext("staff") or "1").strip()


def _duration(el) -> int:
    try:
        return int((el.findtext("duration") or "0").strip())
    except ValueError:
        return 0


def _timeline(measure):
    """(element, onset) for every note and clef of a measure, in file order."""
    now, last = 0, 0
    for el in measure:
        if el.tag == "note":
            if el.find("chord") is not None:
                yield el, last
                continue
            last = now
            yield el, now
            if el.find("grace") is None:
                now += _duration(el)
        elif el.tag == "backup":
            now -= _duration(el)
        elif el.tag == "forward":
            now += _duration(el)
        elif el.tag == "attributes":
            for clef in el.findall("clef"):
                yield clef, now


def _repitch(note, old: tuple, new: tuple, fifths: int, carried: dict) -> bool:
    pitch = note.find("pitch")
    if pitch is None:
        return False
    try:
        step = pitch.findtext("step").strip()
        octave = int(pitch.findtext("octave").strip())
    except (AttributeError, ValueError):
        return False
    position = _diatonic(step, octave) - _bottom_line(old)
    target = position + _bottom_line(new)
    new_step, new_octave = _STEPS[target % 7], target // 7
    accidental = (note.findtext("accidental") or "").strip()
    if accidental in _ACCIDENTAL_ALTER:
        alter = _ACCIDENTAL_ALTER[accidental]
        carried[target] = alter
    elif target in carried:
        alter = carried[target]
    else:
        alter = _key_alter(fifths, new_step)
    pitch.find("step").text = new_step
    pitch.find("octave").text = str(new_octave)
    alter_el = pitch.find("alter")
    if alter:
        if alter_el is None:
            alter_el = ET.Element("alter")
            pitch.insert(1, alter_el)
        alter_el.text = str(alter)
    elif alter_el is not None:
        pitch.remove(alter_el)
    return True


def drop_misread_baritone_clefs(result_path: Path) -> int:
    """Remove baritone-clef changes the page does not print, and pitch the
    notes they governed against the clef really in force.

    Audiveris matches a column of stacked heads (a chord of seconds, a
    cluster of whole notes, a chord with its flats) as an F clef, and
    because the glyph is centred on the middle line it names it the
    baritone clef, F on line 3. That clef is out of use in printed music:
    a part changes between treble and bass, never to it. So a change TO
    the baritone clef after the part began in another clef is a misread.
    It is dropped, and every note of that staff it governed (from its
    place in the bar to the staff's next clef change) was pitched against
    it by the engine: the note keeps its place on the staff and takes the
    pitch that place has under the clef in force, with its own accidental,
    one carried from earlier in the bar, or the key signature. A part that
    begins in the baritone clef is left alone. Returns clefs removed."""
    tree = ET.parse(result_path)
    removed = 0
    for part in tree.getroot().findall("part"):
        in_force: dict[str, tuple] = {}      # staff -> clef the page prints
        misread: dict[str, tuple | None] = {}  # staff -> real clef under a dropped one
        fifths = 0
        for measure in part.findall("measure"):
            for attrs in measure.findall("attributes"):
                for key in attrs.findall("key"):
                    try:
                        fifths = int((key.findtext("fifths") or "0").strip())
                    except ValueError:
                        pass
            timeline = list(_timeline(measure))
            # This bar's clef changes in time order: (onset, staff, the real
            # clef its notes are to be read in when the change was misread)
            changes = []
            for el, onset in timeline:
                if el.tag != "clef":
                    continue
                clef = _clef_key(el)
                if clef is None:
                    continue
                staff = _staff(el)
                prior = in_force.get(staff)
                if _is_baritone(clef) and prior is not None and not _is_baritone(prior):
                    for attrs in measure.findall("attributes"):
                        if el in list(attrs):
                            attrs.remove(el)
                            if len(attrs) == 0:
                                measure.remove(attrs)
                    changes.append((onset, staff, prior))
                    removed += 1
                else:
                    in_force[staff] = clef
                    changes.append((onset, staff, None))
            start = dict(misread)
            for _, staff, real in changes:
                misread[staff] = real
            carried: dict[str, dict] = {}
            for el, onset in timeline:
                if el.tag != "note":
                    continue
                staff = _note_staff(el)
                real = start.get(staff)
                for at, clef_staff, real_then in changes:
                    if clef_staff == staff and at <= onset:
                        real = real_then
                if real is not None:
                    _repitch(el, ("F", 3, 0), real, fifths, carried.setdefault(staff, {}))
    if removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return removed


# --------------------------------------------------------------------------- #
# The Audiveris project, system by system
# --------------------------------------------------------------------------- #

def _systems(result_root) -> list[list]:
    """The export's measures grouped by system: a measure that opens a
    system or a page carries a <print> saying so."""
    part = result_root.find("part")
    out: list[list] = []
    for i, measure in enumerate(part.findall("measure") if part is not None else []):
        opens = i == 0 or any(p.get("new-system") == "yes" or p.get("new-page") == "yes"
                              for p in measure.findall("print"))
        if opens or not out:
            out.append([])
        out[-1].append(measure)
    return out


class _ProjectSystem:
    """One system of an Audiveris sheet: its staves, stacks (bars) and the
    inters with the relations between them."""

    def __init__(self, sheet: str, system, interline: float):
        self.sheet, self.system, self.il = sheet, system, interline
        self.staff_ids = [st.get("id") for st in system.iter("staff")
                          if st.find("lines") is not None]
        self.staff_tops = []
        for st in system.iter("staff"):
            lines = st.find("lines")
            if lines is not None:
                point = lines.find("line/point")
                self.staff_tops.append(float(point.get("y")))
        self.stacks = [(float(s.get("left")), float(s.get("right")))
                       for s in system.findall("stack")]
        part = system.find("part")
        self.measures = part.findall("measure") if part is not None else []
        inters = system.find("sig/inters")
        self.inters = {e.get("id"): e for e in (inters if inters is not None else [])}
        self.links: dict[str, list[tuple[str, str]]] = {}
        relations = system.find("sig/relations")
        for rel in relations if relations is not None else []:
            kind = rel[0].tag if len(rel) else ""
            self.links.setdefault(rel.get("source"), []).append((kind, rel.get("target")))
            self.links.setdefault(rel.get("target"), []).append((kind + "<", rel.get("source")))

    def linked(self, inter_id: str, kind: str) -> list:
        return [self.inters[t] for k, t in self.links.get(inter_id, [])
                if k == kind and t in self.inters]

    def staff_number(self, inter) -> int | None:
        try:
            return self.staff_ids.index(inter.get("staff")) + 1
        except ValueError:
            return None


def _project_systems(omr_path: Path) -> list[_ProjectSystem]:
    out = []
    with zipfile.ZipFile(omr_path) as archive:
        sheets = sorted({n.split("/")[0] for n in archive.namelist() if n.startswith("sheet#")},
                        key=lambda s: int(s.split("#")[1]))
        for sheet in sheets:
            root = ET.fromstring(archive.read(f"{sheet}/{sheet}.xml").decode("utf-8", "replace"))
            interline = root.find("scale/interline")
            if interline is None:
                continue
            for system in root.iter("system"):
                out.append(_ProjectSystem(sheet, system, float(interline.get("main"))))
    return out


def _paired_systems(result_root, omr_path: Path):
    """(export measures, project system) for every system whose bars pair
    one to one: the export and the project must hold the same number of
    systems, and a system is used only when both count the same bars."""
    exported = _systems(result_root)
    project = _project_systems(omr_path)
    if not project or len(exported) != len(project):
        return []
    return [(m, s) for m, s in zip(exported, project)
            if len(m) == len(s.stacks) == len(s.measures)]


def _clefs_by_measure(part) -> dict[int, dict[str, tuple]]:
    """Clef of each staff in force at each measure's first note (by id):
    the clefs before it, and the measure's own up to that note."""
    in_force: dict[str, tuple] = {}
    out: dict[int, dict[str, tuple]] = {}
    for measure in part.findall("measure"):
        recorded = False
        for el in measure:
            if el.tag == "note" and not recorded:
                out[id(measure)] = dict(in_force)
                recorded = True
            for clef in el.findall("clef") if el.tag == "attributes" else []:
                key = _clef_key(clef)
                if key is not None:
                    in_force[_staff(clef)] = key
        if not recorded:
            out[id(measure)] = dict(in_force)
    return out


def _fifths_by_measure(part) -> dict[int, int]:
    fifths, out = 0, {}
    for measure in part.findall("measure"):
        for attrs in measure.findall("attributes"):
            for key in attrs.findall("key"):
                try:
                    fifths = int((key.findtext("fifths") or "0").strip())
                except ValueError:
                    pass
        out[id(measure)] = fifths
    return out


def _divisions_by_measure(part) -> dict[int, int]:
    divisions, out = 1, {}
    for measure in part.findall("measure"):
        for attrs in measure.findall("attributes"):
            text = (attrs.findtext("divisions") or "").strip()
            if text.isdigit() and int(text):
                divisions = int(text)
        out[id(measure)] = divisions
    return out


# --------------------------------------------------------------------------- #
# A bar the export left empty, written from the heads the project holds
# --------------------------------------------------------------------------- #

# Rests sit on the staff; one printed off it is moved a few steps at most.
_REST_PITCH_MAX = 8

_BEAM_TYPES = {1: "eighth", 2: "16th", 3: "32nd", 4: "64th"}
_ALTER_SHAPES = {"SHARP": 1, "FLAT": -1, "NATURAL": 0, "DOUBLE_SHARP": 2, "DOUBLE_FLAT": -2}


def _bar_chords(ps: _ProjectSystem, k: int):
    """The chords of project bar `k` as (x, staff, [(pitch, head)], beams,
    beam group id), or None when the bar holds anything this rule does not
    read: a rest, a void head, a dot, a chord with no beam, two chords at
    one place (a second voice), or a head with no staff."""
    measure = ps.measures[k]
    left, right = ps.stacks[k]
    for e in ps.inters.values():
        b = e.find("bounds")
        if b is None or not left <= float(b.get("x")) < right:
            continue
        if e.tag in ("augmentation-dot", "flag"):
            return None
        if e.tag == "rest" and not _off_staff(e):
            return None
    chords = []
    for chord_id in (measure.findtext("head-chords") or "").split():
        chord = ps.inters.get(chord_id)
        if chord is None:
            return None
        heads = ps.linked(chord_id, "containment")
        stems = ps.linked(chord_id, "chord-stem")
        if not heads or len(stems) != 1:
            return None
        beams = ps.linked(stems[0].get("id"), "beam-stem<")
        if not beams or len(beams) > 4:
            return None
        groups = {g.get("id") for b in beams for g in ps.linked(b.get("id"), "containment<")}
        staffs = {ps.staff_number(h) for h in heads}
        if len(staffs) != 1 or None in staffs:
            return None
        notes = []
        for head in heads:
            if head.get("shape") != "NOTEHEAD_BLACK":
                return None
            try:
                pitch = int(round(float(head.get("pitch"))))
            except (TypeError, ValueError):
                return None
            alters = ps.linked(head.get("id"), "alter-head<")
            alter = _ALTER_SHAPES.get(alters[0].get("shape")) if alters else None
            notes.append((pitch, alter))
        x = float(chord.find("bounds").get("x"))
        chords.append((x, staffs.pop(), sorted(notes, reverse=True), len(beams),
                       min(groups) if groups else None))
    chords.sort(key=lambda c: c[0])
    for a, b in zip(chords, chords[1:]):
        if b[0] - a[0] < 0.5 * ps.il:
            return None
    return chords


def _off_staff(rest) -> bool:
    """A "rest" Audiveris placed more than two ledger lines off its staff
    is another glyph: the bar number over a system's first bar reads as an
    eighth rest at pitch -10."""
    try:
        return abs(float(rest.get("pitch"))) > _REST_PITCH_MAX
    except (TypeError, ValueError):
        return False


def _beam_marks(chords) -> list[list[str]]:
    """begin / continue / end per beam level for each chord, by beam group."""
    marks = [[] for _ in chords]
    for level in range(1, 5):
        run: list[int] = []

        def close():
            if len(run) >= 2:
                for j, i in enumerate(run):
                    marks[i].append("begin" if j == 0 else "end" if j == len(run) - 1
                                    else "continue")
            elif len(run) == 1:
                marks[run[0]].append("forward hook")

        for i, chord in enumerate(chords):
            if chord[3] >= level and run and chords[run[-1]][4] == chord[4]:
                run.append(i)
            else:
                close()
                run = [i] if chord[3] >= level else []
        close()
    return marks


def _write_bar(measure, ps: _ProjectSystem, k: int, chords, clefs: dict, fifths: int,
               divisions: int) -> int:
    left = ps.stacks[k][0]
    tenth = ps.il / 10
    beams = _beam_marks(chords)
    carried: dict[tuple[int, int], int] = {}
    insert_at = len(measure)
    for i, el in enumerate(list(measure)):
        if el.tag in ("barline",) and el.get("location") != "left":
            insert_at = i
            break
    written = 0
    for (x, staff, notes, beam_count, _), marks in zip(chords, beams):
        clef = clefs.get(str(staff))
        if clef is None:
            return 0
        duration = Fraction(divisions, 2 ** beam_count)
        if duration.denominator != 1:
            return 0
        middle = _bottom_line(clef) + 4
        for j, (pitch, alter) in enumerate(notes):
            target = middle - pitch
            step, octave = _STEPS[target % 7], target // 7
            if alter is not None:
                carried[(staff, target)] = alter
            alter = carried.get((staff, target), _key_alter(fifths, step))
            note = ET.Element("note", {"default-x": str(round((x - left) / tenth))})
            if j:
                ET.SubElement(note, "chord")
            p = ET.SubElement(note, "pitch")
            ET.SubElement(p, "step").text = step
            if alter:
                ET.SubElement(p, "alter").text = str(alter)
            ET.SubElement(p, "octave").text = str(octave)
            ET.SubElement(note, "duration").text = str(int(duration))
            ET.SubElement(note, "voice").text = "1"
            ET.SubElement(note, "type").text = _BEAM_TYPES[beam_count]
            ET.SubElement(note, "stem").text = "up" if staff == 2 else "down"
            ET.SubElement(note, "staff").text = str(staff)
            for level, mark in enumerate(marks, start=1):
                ET.SubElement(note, "beam", {"number": str(level)}).text = mark
            measure.insert(insert_at, note)
            insert_at += 1
            written += 1
    return written


def write_empty_bars_from_project(result_path: Path, omr_path: Path | None) -> int:
    """Write the notes of a bar the export left empty from the heads the
    Audiveris project holds for it.

    Audiveris gives up on a bar whose rhythm it cannot make add up (a run
    of beamed notes longer than the meter, an unmarked tuplet) and exports
    it empty, though its project still has every head, with its staff, its
    place on the staff, its stem and its beams. When every chord of that
    bar is a black head on a beamed stem (the value is the beam count), one
    voice reads it left to right, and the export and the project pair the
    bar exactly (same systems, same bars in the system), the bar is written:
    each head on the staff it is printed on, pitched against that staff's
    clef, with its printed accidental or the key's. Anything else in the bar
    (a rest, a dot, a void head, a flag, two voices) leaves it empty.
    Returns notes written."""
    if omr_path is None or not Path(omr_path).exists():
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    parts = root.findall("part")
    if len(parts) != 1:
        return 0
    part = parts[0]
    clefs, fifths, divisions = (_clefs_by_measure(part), _fifths_by_measure(part),
                                _divisions_by_measure(part))
    written = 0
    for measures, ps in _paired_systems(root, Path(omr_path)):
        for k, measure in enumerate(measures):
            if any(n.find("pitch") is not None or n.find("unpitched") is not None
                   for n in measure.findall("note")):
                continue
            chords = _bar_chords(ps, k)
            if not chords:
                continue
            for el in list(measure):
                if el.tag in ("note", "backup", "forward"):
                    measure.remove(el)
            written += _write_bar(measure, ps, k, chords, clefs[id(measure)],
                                  fifths[id(measure)], divisions[id(measure)])
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


# --------------------------------------------------------------------------- #
# 8va brackets
# --------------------------------------------------------------------------- #

# The bracket's dashes, in interlines: each short and thin, a run of at
# least OTTAVA_DASHES of them on one line with gaps under OTTAVA_GAP.
OTTAVA_DASH_W = (0.3, 1.3)
OTTAVA_DASH_H = 0.6
OTTAVA_GAP = 1.2
OTTAVA_DASHES = 4


def _holes(mask) -> int:
    import cv2
    import numpy as np
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_SIMPLE)
    return 0 if hierarchy is None else sum(1 for h in hierarchy[0] if h[3] != -1)


def find_ottavas(ink, ps: _ProjectSystem) -> list[tuple[float, float]]:
    """(left, right) page x of every complete 8va bracket over the system's
    top staff: a figure 8 (two closed loops, 1.2 to 3 interlines tall) at
    the left of a dashed line, the line closed at its right end by a short
    downward hook. A bracket that runs on past the system's end (no hook)
    or has no 8 is not taken: where it ends, or that it is an 8va and not
    an 8vb or a 15ma, is then not on the ink."""
    import cv2
    import numpy as np
    if not ps.staff_tops or not ps.stacks:
        return []
    il = ps.il
    top = ps.staff_tops[0]
    left, right = int(ps.stacks[0][0] - 4 * il), int(ps.stacks[-1][1])
    y0, y1 = max(0, int(top - 7 * il)), int(top - 1 * il)
    left = max(0, left)
    region = ink[y0:y1, left:right].astype(np.uint8)
    if region.size == 0:
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    comps = [(left + x, y0 + y, w, h, a, i) for i, (x, y, w, h, a) in enumerate(stats) if i]
    dashes = sorted(c for c in comps
                    if OTTAVA_DASH_W[0] * il <= c[2] <= OTTAVA_DASH_W[1] * il
                    and c[3] <= OTTAVA_DASH_H * il and c[4] >= 0.6 * c[2] * c[3])
    runs: list[list] = []
    for d in dashes:
        for run in runs:
            last = run[-1]
            if (abs((d[1] + d[3] / 2) - (last[1] + last[3] / 2)) <= 0.25 * il
                    and 0 < d[0] - (last[0] + last[2]) <= OTTAVA_GAP * il):
                run.append(d)
                break
        else:
            runs.append([d])
    out = []
    for run in runs:
        if len(run) < OTTAVA_DASHES:
            continue
        yc = sum(d[1] + d[3] / 2 for d in run) / len(run)
        start, end = run[0][0], run[-1][0] + run[-1][2]
        # the hook may carry the last dash with it (one glyph, an L turned over)
        hooks = [c for c in comps if c[2] <= OTTAVA_DASH_W[1] * il and c[3] >= 0.8 * il
                 and abs(c[0] - end) <= OTTAVA_GAP * il
                 and c[1] <= yc + 0.3 * il and c[1] + c[3] >= yc + 0.7 * il]
        eights = [c for c in comps
                  if c[0] + c[2] < start and start - (c[0] + c[2]) <= 3.5 * il
                  and 1.2 * il <= c[3] <= 3 * il and c[1] <= yc <= c[1] + c[3] + 0.3 * il
                  and _holes(labels[c[1] - y0:c[1] - y0 + c[3],
                                    c[0] - left:c[0] - left + c[2]] == c[5]) == 2]
        if hooks and eights:
            out.append((min(c[0] for c in eights), max(c[0] + c[2] for c in hooks)))
    return out


def _octave_shift(kind: str, voice: str | None):
    """The shift is tied to the voice of the notes under it: a cross-staff
    beam leaves a lower-staff voice's notes on the upper staff, and a
    reader binds a direction with no voice to the staff's own."""
    direction = ET.Element("direction", {"placement": "above"})
    dtype = ET.SubElement(direction, "direction-type")
    ET.SubElement(dtype, "octave-shift", {"type": kind, "size": "8"})
    if voice:
        ET.SubElement(direction, "voice").text = voice
    ET.SubElement(direction, "staff").text = "1"
    return direction


def place_ottavas(result_path: Path, omr_path: Path | None) -> int:
    """Write each complete 8va bracket printed over a grand staff's top
    staff as an <octave-shift>, and raise the notes under it an octave.

    The engines read the heads where they are printed and drop the
    bracket (Audiveris kept its "8va" as a word), so every note under it
    plays an octave low. MusicXML writes a note's sounding pitch and marks
    the printed octave with <octave-shift type="down"> ("printed an octave
    below where it sounds"). The notes are those of the top staff whose
    heads lie between the 8 and the closing hook, found by their place in
    the bar (the export's default-x, in tenths from the bar's left edge).
    Used only on systems the export and the project pair exactly. Returns
    brackets placed."""
    if omr_path is None or not Path(omr_path).exists():
        return 0
    import io

    import numpy as np
    from PIL import Image
    tree = ET.parse(result_path)
    root = tree.getroot()
    if len(root.findall("part")) != 1:
        return 0
    pairs = _paired_systems(root, Path(omr_path))
    if not pairs:
        return 0
    placed = 0
    pages: set[str] = set()
    ink_of: dict[str, object] = {}
    with zipfile.ZipFile(omr_path) as archive:
        for measures, ps in pairs:
            if len(ps.staff_ids) < 2:
                continue
            if ps.sheet not in ink_of:
                ink_of[ps.sheet] = np.asarray(Image.open(io.BytesIO(
                    archive.read(f"{ps.sheet}/BINARY.png"))).convert("L")) < 128
            tenth = ps.il / 10
            spans = find_ottavas(ink_of[ps.sheet], ps)
            touched: set[int] = set()
            for start, end in spans:
                under = []
                for k, measure in enumerate(measures):
                    left = ps.stacks[k][0]
                    for note in measure.findall("note"):
                        try:
                            x = left + float(note.get("default-x")) * tenth
                        except (TypeError, ValueError):
                            continue
                        if (note.find("pitch") is not None and _note_staff(note) == "1"
                                and start - 0.5 * ps.il <= x <= end + 0.5 * ps.il):
                            under.append((k, measure, note))
                if not under:
                    continue
                for _, _, note in under:
                    octave = note.find("pitch/octave")
                    octave.text = str(int(octave.text) + 1)
                first_measure, first = under[0][1], under[0][2]
                last_measure, last = under[-1][1], under[-1][2]
                voice = (first.findtext("voice") or "").strip() or None
                first_measure.insert(list(first_measure).index(first),
                                     _octave_shift("down", voice))
                # after the last note under the bracket and its chord notes
                children = list(last_measure)
                at = children.index(last) + 1
                while at < len(children) and children[at].tag == "note" \
                        and children[at].find("chord") is not None:
                    at += 1
                last_measure.insert(at, _octave_shift("stop", voice))
                placed += 1
                _drop_ottava_words(measures[under[0][0]:under[-1][0] + 1])
                pages.add(ps.sheet.split("#")[-1])
                touched.update(k for k, _, _ in under)
            for k in touched:
                _upper_voice_for_cross_staff_runs(measures[k], ps.stacks[k][0], tenth,
                                                  spans, ps.il)
    if placed:
        _drop_ottava_credits(root, pages)
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return placed


def _upper_voice_for_cross_staff_runs(measure, left: float, tenth: float,
                                      spans: list, il: float) -> None:
    """Number a voice that crosses from the lower staff into an 8va on the
    upper one as an upper-staff voice.

    A voice number means nothing to MusicXML, but readers give each voice
    a home staff from it (Audiveris numbers the lower staff's voices from
    5), and an <octave-shift> on staff 1 then fails to reach the voice's
    upper-staff notes: they are drawn at sounding pitch over ledger lines.
    The voice takes the lowest number from 1 to 4 no other voice of the
    bar uses. Not done when one of the voice's lower-staff notes lies
    under a bracket, where a reader would shift it too."""
    def x_of(note):
        try:
            return left + float(note.get("default-x")) * tenth
        except (TypeError, ValueError):
            return None

    notes = measure.findall("note")
    by_voice: dict[str, list] = {}
    for note in notes:
        by_voice.setdefault((note.findtext("voice") or "1").strip(), []).append(note)
    for voice, members in list(by_voice.items()):
        staffs = {_note_staff(n) for n in members}
        if staffs != {"1", "2"} or voice in ("1", "2", "3", "4"):
            continue
        lower = [x_of(n) for n in members if _note_staff(n) == "2"]
        if any(x is None or any(a - 0.5 * il <= x <= b + 0.5 * il for a, b in spans)
               for x in lower):
            continue
        free = [v for v in ("1", "2", "3", "4") if v not in by_voice]
        if not free:
            continue
        for el in measure:
            if el.tag in ("note", "direction", "forward"):
                v = el.find("voice")
                if v is not None and (v.text or "").strip() == voice:
                    v.text = free[0]
        by_voice[free[0]] = members


_OTTAVA_TEXT = re.compile(r"\s*8\s*v?a\.?\s*", re.I)


def _drop_ottava_credits(root, pages: set[str]) -> None:
    """Audiveris files a small "8va" it cannot attach to a bar as page
    text (a <credit>); a later step would offer it back as a direction."""
    for credit in list(root.findall("credit")):
        words = [w.text or "" for w in credit.findall("credit-words")]
        if (credit.get("page") in pages and words
                and all(_OTTAVA_TEXT.fullmatch(w) for w in words)):
            root.remove(credit)


def _drop_ottava_words(measures) -> None:
    """The "8va" an engine kept as text where the bracket now stands."""
    for measure in measures:
        for direction in list(measure.findall("direction")):
            words = [w.text or "" for w in direction.iter("words")]
            if words and all(_OTTAVA_TEXT.fullmatch(w) for w in words):
                measure.remove(direction)


# --------------------------------------------------------------------------- #
# A staff Audiveris left empty, filled from homr's reading of the same bar
# --------------------------------------------------------------------------- #

def _staff_pitches(measure, staff: str) -> list[tuple[str, str]]:
    return sorted((n.findtext("pitch/step"), n.findtext("pitch/octave"))
                  for n in measure.findall("note")
                  if n.find("pitch") is not None and _note_staff(n) == staff)


def _staff_notes(measure, staff: str) -> list:
    return [n for n in measure.findall("note") if _note_staff(n) == staff]


def _fills_bar(notes, bar: Fraction) -> bool:
    """One voice, laid end to end, exactly as long as the bar."""
    voices = {(n.findtext("voice") or "1").strip() for n in notes}
    if len(voices) != 1:
        return False
    total = sum(_duration(n) for n in notes
                if n.find("chord") is None and n.find("grace") is None)
    return total == bar


def _bar_length(measure_meter) -> Fraction:
    divisions, beats, beat_type = measure_meter
    return Fraction(beats) * 4 / beat_type * divisions


def _meters(part) -> dict[int, tuple[int, Fraction, int]]:
    divisions, beats, beat_type = 1, Fraction(4), 4
    out = {}
    for measure in part.findall("measure"):
        for attrs in measure.findall("attributes"):
            text = (attrs.findtext("divisions") or "").strip()
            if text.isdigit() and int(text):
                divisions = int(text)
            time = attrs.find("time")
            if time is not None:
                try:
                    beats = Fraction((time.findtext("beats") or "").strip())
                    beat_type = int((time.findtext("beat-type") or "").strip())
                except (ValueError, ZeroDivisionError):
                    pass
        out[id(measure)] = (divisions, beats, beat_type)
    return out


def _end_time(measure) -> int:
    now = end = 0
    for el in measure:
        if el.tag == "note" and el.find("chord") is None and el.find("grace") is None:
            now += _duration(el)
        elif el.tag == "backup":
            now -= _duration(el)
        elif el.tag == "forward":
            now += _duration(el)
        end = max(end, now)
    return now


def _copy_staff(base, sec, staff: str, scale: Fraction) -> int:
    import copy
    notes = _staff_notes(sec, staff)
    copies = []
    for n in notes:
        c = copy.deepcopy(n)
        d = c.find("duration")
        if d is not None:
            value = _duration(n) * scale
            if value.denominator != 1:
                return 0
            d.text = str(int(value))
        copies.append(c)
    insert_at = len(base)
    for i, el in enumerate(list(base)):
        if el.tag == "barline" and el.get("location") != "left":
            insert_at = i
            break
    back = _end_time(base)
    if back:
        step = ET.Element("backup")
        ET.SubElement(step, "duration").text = str(back)
        base.insert(insert_at, step)
        insert_at += 1
    for c in copies:
        base.insert(insert_at, c)
        insert_at += 1
    return len(copies)


def fill_empty_staves_from_homr(result_path: Path, homr_path: Path | None) -> int:
    """Fill a staff Audiveris left empty with homr's reading of the bar.

    Audiveris misses notes it cannot fit: whole notes it took for a clef,
    tied whole-note octaves under chords it read. homr reads the same bar
    with them. The two readings pair bar for bar (the fusion step's
    alignment), and a pair is trusted only when the two agree on every
    staff Audiveris did read: the same pitches, step and octave. Then a
    staff with no note at all in Audiveris's bar takes homr's notes for it,
    when they are one voice exactly as long as the bar. A bar Audiveris
    left wholly empty is filled only between two trusted bars whose homr
    counterparts are its homr bar's own neighbours. Grand staff parts only.
    Returns notes written."""
    if homr_path is None or not Path(homr_path).exists():
        return 0
    from app.postprocess import _best_alignment
    tree = ET.parse(result_path)
    base_part = tree.getroot().find("part")
    sec_part = ET.parse(homr_path).getroot().find("part")
    if base_part is None or sec_part is None or len(tree.getroot().findall("part")) != 1:
        return 0
    staves = {(a.findtext("staves") or "").strip() for a in base_part.iter("attributes")}
    if "2" not in staves:
        return 0
    base, sec = base_part.findall("measure"), sec_part.findall("measure")
    matcher = _best_alignment(base, sec)
    pairs: dict[int, int] = {}
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            pairs.update(zip(range(i1, i2), range(j1, j2)))
    base_meter, sec_meter = _meters(base_part), _meters(sec_part)
    clefs = _clefs_by_measure(base_part)
    filled: dict[tuple[int, str], int] = {}

    def read_staves(m) -> list[str]:
        return [s for s in ("1", "2") if _staff_notes(m, s)]

    def trusted(i: int) -> bool:
        j = pairs.get(i)
        if j is None:
            return False
        read = read_staves(base[i])
        return bool(read) and all(_staff_pitches(base[i], s) == _staff_pitches(sec[j], s)
                                  for s in read)

    trust = {i: trusted(i) for i in pairs}
    written = 0
    for i, j in sorted(pairs.items()):
        read = read_staves(base[i])
        if read:
            if not trust[i]:
                continue
        elif not (trust.get(i - 1) and trust.get(i + 1)
                  and pairs.get(i - 1) == j - 1 and pairs.get(i + 1) == j + 1):
            continue
        b_div = base_meter[id(base[i])]
        s_div = sec_meter[id(sec[j])]
        if _bar_length(b_div) / b_div[0] != _bar_length(s_div) / s_div[0]:
            continue
        scale = Fraction(b_div[0], s_div[0])
        for staff in ("1", "2"):
            if staff in read:
                continue
            notes = _staff_notes(sec[j], staff)
            if not notes or any(n.find("pitch") is None for n in notes):
                continue
            clef = clefs[id(base[i])].get(staff)
            if clef is None or not all(_on_or_near(n, clef) for n in notes):
                continue
            if not _fills_bar(notes, _bar_length(s_div)):
                continue
            count = _copy_staff(base[i], sec[j], staff, scale)
            if count:
                filled[(i, staff)] = j
                written += count
    _tie_across(base, sec, filled, pairs)
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


# A note homr puts on a staff Audiveris saw empty is taken only within this
# many steps of the staff's middle line (the staff and four ledger lines).
_NEAR_STAFF_STEPS = 12


def _on_or_near(note, clef: tuple) -> bool:
    try:
        place = _diatonic(note.findtext("pitch/step").strip(),
                          int(note.findtext("pitch/octave").strip()))
    except (AttributeError, ValueError):
        return False
    return abs(place - (_bottom_line(clef) + 4)) <= _NEAR_STAFF_STEPS


def _tie_across(base, sec, filled: dict, pairs: dict) -> None:
    """homr writes a tie as a slur. A copied note whose slur starts, where
    homr's next bar has the same pitch on the same staff with the slur
    stopping, is tied to the note of that pitch that opens our next bar on
    that staff (copied or read by Audiveris). Every copied slur is then
    dropped: its other end may not have been copied."""
    def slurs(note, kind):
        return [x for x in note.iter("slur") if x.get("type") == kind]

    for (i, staff), j in filled.items():
        if i + 1 >= len(base) or pairs.get(i + 1) != j + 1:
            continue
        stops = {_pitch_key(n) for n in _staff_notes(sec[j + 1], staff) if slurs(n, "stop")}
        opening = [n for n, onset in _timeline(base[i + 1])
                   if n.tag == "note" and onset == 0 and _note_staff(n) == staff
                   and n.find("pitch") is not None]
        for note in _staff_notes(base[i], staff):
            key = _pitch_key(note)
            if not slurs(note, "start") or key not in stops:
                continue
            for later in opening:
                if _pitch_key(later) == key:
                    _add_tie(note, "start")
                    _add_tie(later, "stop")
                    break
    for (i, staff) in filled:
        for note in _staff_notes(base[i], staff):
            for notations in note.findall("notations"):
                for slur in notations.findall("slur"):
                    notations.remove(slur)
                if len(notations) == 0:
                    note.remove(notations)


def _pitch_key(note) -> tuple:
    return (note.findtext("pitch/step"), note.findtext("pitch/alter") or "0",
            note.findtext("pitch/octave"))


def _add_tie(note, kind: str) -> None:
    if any(t.get("type") == kind for t in note.findall("tie")):
        return
    tie = ET.Element("tie", {"type": kind})
    # <tie> follows <duration> in a note
    children = list(note)
    at = next((k + 1 for k, c in enumerate(children) if c.tag == "duration"), len(children))
    while at < len(children) and children[at].tag == "tie":
        at += 1
    note.insert(at, tie)
    notations = note.find("notations")
    if notations is None:
        notations = ET.SubElement(note, "notations")
    ET.SubElement(notations, "tied", {"type": kind})


def drop_words_under_ottavas(result_path: Path) -> int:
    """Remove "8va" text a later step placed from the page in a bar that
    now carries the bracket itself as an <octave-shift>. Returns words removed."""
    tree = ET.parse(result_path)
    removed = 0
    for measure in tree.getroot().iter("measure"):
        if not any(s.get("type") in ("down", "up") for s in measure.iter("octave-shift")):
            continue
        before = len(measure.findall("direction"))
        _drop_ottava_words([measure])
        removed += before - len(measure.findall("direction"))
    if removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return removed
