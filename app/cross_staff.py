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


def _opening_clefs(measure) -> dict[str, tuple]:
    """The clef changes a measure declares before its first note."""
    out: dict[str, tuple] = {}
    for el in measure:
        if el.tag == "note":
            break
        for clef in el.findall("clef") if el.tag == "attributes" else []:
            key = _clef_key(clef)
            if key is not None:
                out[_staff(clef)] = key
    return out


def _places(measure, staff: str, clef: tuple) -> list[int]:
    """Where the notes of `staff` stand on the staff, counted from its
    bottom line, when their pitches are read in `clef`."""
    out = []
    for n in _staff_notes(measure, staff):
        try:
            out.append(_diatonic(n.findtext("pitch/step").strip(),
                                 int(n.findtext("pitch/octave").strip())) - _bottom_line(clef))
        except (AttributeError, ValueError):
            pass
    return sorted(out)


def take_clef_changes_from_homr(result_path: Path, homr_path: Path | None) -> int:
    """Write a clef change Audiveris did not read and homr did, and pitch
    the notes under it.

    Audiveris misses a small clef printed before a barline (the right hand
    going down to the bass clef for two bars): it then pitches those bars
    in the old clef, a sixth too high and two octaves up. homr reads the
    change. The two readings are paired bar for bar; a change homr holds
    at a bar's start, for a passage in which the result has no clef change
    of its own, is taken when the notes agree with it: in every paired bar
    of the passage where both engines read notes on that staff, they stand
    on the same lines and spaces - which gives homr's pitches only under
    homr's clef - and there are at least two such notes. The clef goes in
    at the passage's first bar, the clef homr returns to at the bar after
    it, and each note keeps its place on the staff and takes the pitch
    that place has. Returns clef changes written."""
    if homr_path is None or not Path(homr_path).exists():
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    base_part = root.find("part")
    sec_part = ET.parse(homr_path).getroot().find("part")
    if base_part is None or sec_part is None or len(root.findall("part")) != 1:
        return 0
    if "2" not in {(a.findtext("staves") or "").strip() for a in base_part.iter("attributes")}:
        return 0
    base, sec = base_part.findall("measure"), sec_part.findall("measure")
    to_base = {j: i for i, j in _pair_bars(base, sec).items()}
    base_clefs = _clefs_by_measure(base_part)
    fifths = _fifths_by_measure(base_part)

    written = 0
    for staff in ("1", "2"):
        # homr's clef per bar, and the bars where it changes
        current, per_bar, changes = None, [], []
        for j, m in enumerate(sec):
            new = _opening_clefs(m).get(staff)
            if new is not None and current is not None and new != current:
                changes.append(j)
            current = new or current
            per_bar.append(current)
        for n, j in enumerate(changes):
            stop = changes[n + 1] if n + 1 < len(changes) else len(sec)
            old, new = per_bar[j - 1], per_bar[j]
            if j not in to_base or (stop < len(sec) and stop not in to_base):
                continue
            first = to_base[j]
            last = to_base[stop] if stop < len(sec) else len(base)
            if last - first != stop - j:
                continue  # a bar one engine holds and the other does not
            ours = base[first:last]
            if any(base_clefs[id(m)].get(staff) != old for m in ours) or any(
                    _staff(c) == staff for m in ours for c in m.iter("clef")):
                continue
            agreeing = 0
            for k, m in enumerate(ours):
                theirs = sec[j + k]
                mine, yours = _places(m, staff, old), _places(theirs, staff, new)
                if not mine or not yours:
                    continue
                if to_base.get(j + k) != first + k or mine != yours:
                    agreeing = -1
                    break
                agreeing += len(mine)
            if agreeing < 2:
                continue
            for m in ours:
                carried: dict = {}
                for note in _staff_notes(m, staff):
                    _repitch(note, old, new, fifths[id(m)], carried)
                    _replace_rest(note, old, new)
            _open_with_clef(ours[0], staff, new)
            if last < len(base) and per_bar[stop] is not None:
                _open_with_clef(base[last], staff, per_bar[stop])
            written += 1
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


def _replace_rest(note, old: tuple, new: tuple) -> None:
    """Keep a rest at its height on the staff under a new clef: its place
    is written as the pitch that height has."""
    rest = note.find("rest")
    if rest is None or rest.find("display-step") is None:
        return
    try:
        at = _diatonic(rest.findtext("display-step").strip(),
                       int(rest.findtext("display-octave").strip()))
    except (AttributeError, ValueError):
        return
    at += _bottom_line(new) - _bottom_line(old)
    rest.find("display-step").text = _STEPS[at % 7]
    rest.find("display-octave").text = str(at // 7)


def _open_with_clef(measure, staff: str, clef: tuple) -> None:
    """Declare `clef` for `staff` at the measure's start, replacing a clef
    the measure already opens that staff with."""
    sign, line, shift = clef
    attrs = None
    for el in measure:
        if el.tag == "note":
            break
        if el.tag == "attributes":
            attrs = el
            for old in [c for c in el.findall("clef") if _staff(c) == staff]:
                el.remove(old)
    if attrs is None:
        attrs = ET.Element("attributes")
        at = sum(1 for el in measure if el.tag == "print")
        measure.insert(at, attrs)
    el = ET.Element("clef", {"number": staff})
    ET.SubElement(el, "sign").text = sign
    ET.SubElement(el, "line").text = str(line)
    if shift:
        ET.SubElement(el, "clef-octave-change").text = str(shift)
    # <clef> follows divisions, key, time, staves, part-symbol, instruments
    at = sum(1 for c in attrs if c.tag in ("footnote", "level", "divisions", "key", "time",
                                           "staves", "part-symbol", "instruments", "clef"))
    attrs.insert(at, el)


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


def _bar_chords(ps: _ProjectSystem, k: int, stub_dots: set[str] = frozenset()):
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
        if e.tag == "flag" or (e.tag == "augmentation-dot" and e.get("id") not in stub_dots):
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
    ink_of: dict[str, object] = {}
    for measures, ps in _paired_systems(root, Path(omr_path)):
        for k, measure in enumerate(measures):
            if any(n.find("pitch") is not None or n.find("unpitched") is not None
                   for n in measure.findall("note")):
                written += _complete_cut_bar(measure, ps, k, clefs[id(measure)],
                                             fifths[id(measure)], divisions[id(measure)],
                                             omr_path, ink_of)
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


def _sounding(measure) -> list[tuple[str, str, str]]:
    """(staff, step, octave) of every note that is not a rest or a grace,
    in file order."""
    return [(_note_staff(n), n.findtext("pitch/step"), n.findtext("pitch/octave"))
            for n in measure.findall("note")
            if n.find("pitch") is not None and n.find("grace") is None]


def _complete_cut_bar(measure, ps: _ProjectSystem, k: int, clefs: dict, fifths: int,
                      divisions: int, omr_path: Path, ink_of: dict) -> int:
    """Rewrite from the project a bar the export cut short.

    When a bar's beamed run is longer than the meter, Audiveris exports
    the notes that fit and drops the rest, though its project still holds
    every head. The bar is rewritten from the project (as an empty bar
    is, `write_empty_bars_from_project`) only when every chord of it reads
    under that rule (augmentation dots that are ledger-line ends,
    `_ledger_dot`, do not count) and the export's notes are, staff, step
    and octave in order, exactly the project's first notes: the export is
    the project's read with its end cut off. Returns notes written."""
    dots = [e for e in ps.inters.values() if e.tag == "augmentation-dot"
            and _bounds(e) and ps.stacks[k][0] <= _bounds(e)[0] < ps.stacks[k][1]]
    stubs: set[str] = set()
    if dots:
        if ps.sheet not in ink_of:
            import io

            import numpy as np
            from PIL import Image
            with zipfile.ZipFile(omr_path) as archive:
                ink_of[ps.sheet] = np.asarray(Image.open(io.BytesIO(
                    archive.read(f"{ps.sheet}/BINARY.png"))).convert("L")) < 128
        ink = ink_of[ps.sheet]
        for dot in dots:
            heads = [h for h in ps.linked(dot.get("id"), "augmentation") if h.tag == "head"]
            if heads and all(_ledger_dot(ps, ink, dot, h) for h in heads) \
                    and not _printed_dot_near(ps, ink, heads):
                stubs.add(dot.get("id"))
        if len(stubs) != len(dots):
            return 0
    chords = _bar_chords(ps, k, stubs)
    if not chords:
        return 0
    draft = ET.Element("measure")
    if not _write_bar(draft, ps, k, chords, clefs, fifths, divisions):
        return 0
    have, full = _sounding(measure), _sounding(draft)
    if not have or len(have) >= len(full) or full[:len(have)] != have:
        return 0
    if any(n.find("rest") is not None or n.find("grace") is not None
           for n in measure.findall("note")):
        return 0
    # a direction (a dynamic, a word) keeps its place: before the first
    # note that sounds at or after the time it stood at
    placed, now = [], 0
    for el in list(measure):
        if el.tag == "note":
            if el.find("chord") is None:
                now += _duration(el)
        elif el.tag == "backup":
            now -= _duration(el)
        elif el.tag == "forward":
            now += _duration(el)
        elif el.tag == "direction":
            placed.append((now, el))
            continue
        else:
            continue
        measure.remove(el)
    for _, el in placed:
        measure.remove(el)
    written = _write_bar(measure, ps, k, chords, clefs, fifths, divisions)
    onsets = list(_timeline(measure))
    for when, el in placed:
        at = next((n for n, onset in onsets if n.tag == "note" and onset >= when
                   and n.find("chord") is None), None)
        children = list(measure)
        measure.insert(children.index(at) if at is not None else len(children), el)
    return written


# --------------------------------------------------------------------------- #
# Augmentation dots that are the end of a ledger line
# --------------------------------------------------------------------------- #

# A dot on a line row: its centre within this share of a step (half a
# space) of a staff line or ledger line position.
LEDGER_DOT_ROW = 0.15
# A printed dot near a head: a blob this size (interlines) in the space
# right of it, at most DOT_REACH_IL from the head.
DOT_SIZE_IL = (0.2, 0.9)
DOT_REACH_IL = 1.6


def _bounds(inter) -> tuple[float, float, float, float] | None:
    b = inter.find("bounds")
    if b is None:
        return None
    return tuple(float(b.get(k)) for k in ("x", "y", "w", "h"))


def _ledger_dot(ps: _ProjectSystem, ink, dot, head) -> bool:
    """A dot Audiveris read in the end of the ledger line a head sits on.

    A head on a ledger line in this kind of hand has its ledger stick out
    right of it; Audiveris takes the stub for an augmentation dot. The
    stub lies on a line row (a dot is printed in a space), and a solid
    row of ink runs from the head's right edge to the dot's middle."""
    db, hb = _bounds(dot), _bounds(head)
    staff = ps.staff_number(dot)
    if db is None or hb is None or staff is None or staff > len(ps.staff_tops):
        return False
    step = ps.il / 2
    row = (db[1] + db[3] / 2 - ps.staff_tops[staff - 1]) / step
    if abs(row / 2 - round(row / 2)) * 2 > LEDGER_DOT_ROW:
        return False
    x0, x1 = int(hb[0] + hb[2] - 2), int(db[0] + db[2] / 2)
    if x1 <= x0:
        return True
    return any(ink[y, x0:x1 + 1].all() for y in range(int(db[1]), int(db[1] + db[3])))


def _printed_dot_near(ps: _ProjectSystem, ink, heads) -> bool:
    """A separate dot-sized blob in the space right of one of `heads`."""
    import cv2
    import numpy as np
    il = ps.il
    for head in heads:
        hb = _bounds(head)
        if hb is None:
            continue
        x0, x1 = int(hb[0] + hb[2]), int(hb[0] + hb[2] + DOT_REACH_IL * il)
        y0, y1 = int(hb[1] - 0.6 * il), int(hb[1] + hb[3] + 0.6 * il)
        window = ink[max(y0, 0):y1, max(x0, 0):x1].astype(np.uint8)
        if not window.size:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(window, connectivity=8)
        for x, y, w, h, area in stats[1:]:
            inside = x > 0 and y > 0 and x + w < window.shape[1] and y + h < window.shape[0]
            if (inside and DOT_SIZE_IL[0] * il <= w <= DOT_SIZE_IL[1] * il
                    and DOT_SIZE_IL[0] * il <= h <= DOT_SIZE_IL[1] * il
                    and area >= 0.4 * w * h):
                return True
    return False


def _false_dot_heads(ps: _ProjectSystem, ink) -> set[str]:
    """Heads whose only augmentation dots are ledger stubs, with no
    printed dot right of the head."""
    dotted: dict[str, list[bool]] = {}
    for dot in ps.inters.values():
        if dot.tag != "augmentation-dot":
            continue
        for head in ps.linked(dot.get("id"), "augmentation"):
            if head.tag == "head":
                dotted.setdefault(head.get("id"), []).append(_ledger_dot(ps, ink, dot, head))
    return {h for h, stubs in dotted.items()
            if all(stubs) and not _printed_dot_near(ps, ink, [ps.inters[h]])}


def drop_ledger_dots(result_path: Path, omr_path: Path | None) -> int:
    """Take off the augmentation dot Audiveris read in the end of a ledger
    line (`_ledger_dot`) from the notes it exported with it.

    A chord loses its dot when every head of it on the project's page at
    that place carries only stub dots and no printed dot sits right of
    any of them. The note keeps its type and loses a third of its
    duration; the voice's backup after it shrinks to match. Used only on
    systems the export and the project pair exactly. Returns chords
    changed."""
    if omr_path is None or not Path(omr_path).exists():
        return 0
    import io

    import numpy as np
    from PIL import Image
    tree = ET.parse(result_path)
    root = tree.getroot()
    if len(root.findall("part")) != 1:
        return 0
    changed = 0
    ink_of: dict[str, object] = {}
    with zipfile.ZipFile(omr_path) as archive:
        for measures, ps in _paired_systems(root, Path(omr_path)):
            if not any(e.tag == "augmentation-dot" for e in ps.inters.values()):
                continue
            if ps.sheet not in ink_of:
                ink_of[ps.sheet] = np.asarray(Image.open(io.BytesIO(
                    archive.read(f"{ps.sheet}/BINARY.png"))).convert("L")) < 128
            ink = ink_of[ps.sheet]
            false_heads = _false_dot_heads(ps, ink)
            if not false_heads:
                continue
            heads = [e for e in ps.inters.values() if e.tag == "head"]
            for k, measure in enumerate(measures):
                changed += _undot(measure, ps, k, heads, false_heads)
    if changed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return changed


def _undot(measure, ps: _ProjectSystem, k: int, heads, false_heads: set[str]) -> int:
    left = ps.stacks[k][0]
    tenth = ps.il / 10
    children = list(measure)
    changed = 0
    groups: list[list] = []
    for el in children:
        if el.tag == "note":
            if el.find("chord") is not None and groups:
                groups[-1].append(el)
            else:
                groups.append([el])
    for group in groups:
        first = group[0]
        if first.find("dot") is None or first.find("grace") is not None:
            continue
        try:
            x = left + float(first.get("default-x")) * tenth
        except (TypeError, ValueError):
            continue
        staff = int(_note_staff(first))
        at = [h for h in heads if ps.staff_number(h) == staff
              and _bounds(h)[0] - 0.5 * ps.il <= x <= _bounds(h)[0] + _bounds(h)[2] + 0.5 * ps.il]
        dotted = [h for h in at if ps.linked(h.get("id"), "augmentation<")]
        if not dotted or any(h.get("id") not in false_heads for h in dotted):
            continue
        duration = _duration(first)
        if duration % 3:
            continue
        cut = duration // 3
        for note in group:
            dots = note.findall("dot")
            note.remove(dots[-1])
            d = note.find("duration")
            if d is not None:
                d.text = str(_duration(note) - cut)
        rest = list(measure)
        for el in rest[rest.index(group[-1]) + 1:]:
            if el.tag == "backup":
                d = el.find("duration")
                d.text = str(max(_duration(el) - cut, 0))
                break
        changed += 1
    return changed


# --------------------------------------------------------------------------- #
# 8va brackets
# --------------------------------------------------------------------------- #

# The bracket's dashes, in interlines: each short and thin, a run of at
# least OTTAVA_DASHES of them on one line with gaps under OTTAVA_GAP.
OTTAVA_DASH_W = (0.3, 1.3)
OTTAVA_DASH_H = 0.6
OTTAVA_GAP = 1.2
OTTAVA_DASHES = 4
OTTAVA_B_RISE = 0.2
# a bracket that goes on in the next line stops this close to the line's end
OTTAVA_RUN_ON = 4.0


def _holes(mask) -> int:
    import cv2
    import numpy as np
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_SIMPLE)
    return 0 if hierarchy is None else sum(1 for h in hierarchy[0] if h[3] != -1)


def find_ottavas(ink, ps: _ProjectSystem, below: bool = False,
                 limit: float | None = None,
                 edge: float | None = None) -> list[tuple[float, float]]:
    """(left, right) page x of every complete 8va bracket over the system's
    top staff: a figure 8 (two closed loops, 1.2 to 3 interlines tall) at
    the left of a dashed line, the line closed at its right end by a short
    downward hook. A bracket that runs on past the system's end (no hook)
    or has no 8 is not taken: where it ends, or that it is an 8va and not
    an 8vb or a 15ma, is then not on the ink.

    With `below`, the 8vb brackets under the bottom staff: the same shape
    with the hook turned up. A bracket with no hook that runs to the
    line's end goes on in the next line (which opens with its own "(8)")
    and is taken to the end. Between two systems the hook says whose
    the line is (down: the system below, up: the one above), so with
    `edge`, the page y of the neighbouring system's staff on that side,
    the whole gap is searched. A line with no hook is taken only on this
    side of `limit`, the y halfway to that neighbour."""
    import cv2
    import numpy as np
    if not ps.staff_tops or not ps.stacks:
        return []
    il = ps.il
    top = ps.staff_tops[0]
    left, right = int(ps.stacks[0][0] - 4 * il), int(ps.stacks[-1][1] + 2 * il)
    y0, y1 = max(0, int(top - 7 * il)), int(top - 1 * il)
    if below:
        bottom = ps.staff_tops[-1] + 4 * il
        y0, y1 = int(bottom + 1 * il), int(bottom + 9 * il)
        if edge is not None:
            y1 = max(y1, int(edge - il))
    elif edge is not None:
        y0 = min(y0, int(edge + il))
    left = max(0, left)
    region = ink[y0:y1, left:right].astype(np.uint8)
    if region.size == 0:
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    comps = [(left + x, y0 + y, w, h, a, i) for i, (x, y, w, h, a) in enumerate(stats) if i]
    dashes = sorted(c for c in comps
                    if OTTAVA_DASH_W[0] * il <= c[2] <= OTTAVA_DASH_W[1] * il
                    and c[3] <= OTTAVA_DASH_H * il
                    and c[4] >= 0.25 * c[2] * c[3])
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
        if len(run) < OTTAVA_DASHES - 1:
            continue
        short = len(run) < OTTAVA_DASHES  # taken only with its 8 and its hook
        yc = sum(d[1] + d[3] / 2 for d in run) / len(run)
        start, end = run[0][0], run[-1][0] + run[-1][2]
        # a long line on a leaning page: its height at each end
        y_start = sum(d[1] + d[3] / 2 for d in run[:3]) / len(run[:3])
        y_end = sum(d[1] + d[3] / 2 for d in run[-3:]) / len(run[-3:])
        # the hook may carry the last dash with it (one glyph, an L turned over)
        hooks = [c for c in comps if c[2] <= OTTAVA_DASH_W[1] * il
                 and abs(c[0] - end) <= OTTAVA_GAP * il
                 and (c[3] >= 0.5 * il and c[1] <= y_end - 0.4 * il
                      and y_end - 0.3 * il <= c[1] + c[3] <= y_end + 0.3 * il if below
                      else c[3] >= 0.5 * il and c[1] + c[3] >= y_end + 0.4 * il
                      and y_end - 0.3 * il <= c[1] <= y_end + 0.3 * il)]
        eights = [c for c in comps
                  if c[0] + c[2] < start and start - (c[0] + c[2]) <= 3.5 * il
                  and 1.2 * il <= c[3] <= 3 * il and c[1] <= y_start <= c[1] + c[3] + 0.3 * il
                  and _holes(labels[c[1] - y0:c[1] - y0 + c[3],
                                    c[0] - left:c[0] - left + c[2]] == c[5])
                  in ((1, 2) if below else (2,))]
        rise = _letter_rise(labels, comps, eights, start, left, y0) if eights else None
        # "8vb" ends in a letter with an ascender, "8va" does not (measured
        # on Danzon: 0.33 to 0.44 interlines against 0): a line of the
        # other kind belongs to the neighbouring system
        named = None if rise is None else rise >= OTTAVA_B_RISE * il
        if named is not None and named != below:
            continue
        if hooks and eights:
            out.append((min(c[0] for c in eights), max(c[0] + c[2] for c in hooks)))
        elif eights and not short and end >= ps.stacks[-1][1] - OTTAVA_RUN_ON * il and (
                named is not None or limit is None
                or (yc < limit if below else yc > limit)):
            # no hook: the bracket runs on to the next line
            out.append((min(c[0] for c in eights), float(ps.stacks[-1][1])))
    return out


def _letter_rise(labels, comps, eights, start, left, y0):
    """How much higher the last letter after a bracket's 8 stands than the
    first, in pixels: "vb" ends in a letter with an ascender, "va" does
    not. Brackets round the mark (taller than the 8) are left out. None
    when no letters stand between the 8 and the line."""
    import numpy as np
    eight = max(eights, key=lambda c: c[0])
    x0, x1 = eight[0] + eight[2], start
    letters = [c for c in comps if x0 - 2 <= c[0] and c[0] + c[2] <= x1 + 2
               and c[3] < 0.95 * eight[3] and c[1] + c[3] > eight[1] and c[1] < eight[1] + eight[3]
               and c[2] * c[3] > 12]
    if not letters:
        return None
    lo, hi = min(c[0] for c in letters), max(c[0] + c[2] for c in letters)
    if hi - lo < 6:
        return None
    tops = {}
    for c in letters:
        mask = labels[c[1] - y0:c[1] - y0 + c[3], c[0] - left:c[0] - left + c[2]] == c[5]
        for k in range(c[2]):
            rows = np.where(mask[:, k])[0]
            if len(rows):
                tops[c[0] + k] = min(tops.get(c[0] + k, 10 ** 9), c[1] + rows[0])
    mid = (lo + hi) / 2
    first = [y for x, y in tops.items() if x < mid]
    last = [y for x, y in tops.items() if x >= mid]
    if not first or not last:
        return None
    return min(first) - min(last)


def _octave_shift(kind: str, voice: str | None, staff: str = "1"):
    """The shift is tied to the voice of the notes under it: a cross-staff
    beam leaves a lower-staff voice's notes on the upper staff, and a
    reader binds a direction with no voice to the staff's own."""
    direction = ET.Element("direction", {"placement": "above" if staff == "1" else "below"})
    dtype = ET.SubElement(direction, "direction-type")
    # numbered by staff: MuseScore pairs a start with the next stop of its
    # number, and unnumbered brackets on two staves get each other's ends
    ET.SubElement(dtype, "octave-shift", {"type": kind, "size": "8", "number": staff})
    if voice:
        ET.SubElement(direction, "voice").text = voice
    ET.SubElement(direction, "staff").text = staff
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
    placed = 0
    pages: set[str] = set()
    ink_of: dict[str, object] = {}
    # The export's own octave shifts. It moves no note for them, so a
    # renderer draws the notes under one an octave off the page, and most
    # are a stray mark or half a bracket (Danzon bar 112: an "8" under one
    # note, where the page prints nothing). The brackets written here are
    # read from the ink, so the export's all go.
    grand = any((a.findtext("staves") or "").strip() == "2" for a in root.iter("attributes"))
    dropped = 0
    for measure in root.iter("measure") if grand else []:
        for direction in list(measure.findall("direction")):
            if direction.find(".//octave-shift") is not None:
                measure.remove(direction)
                dropped += 1

    def ink(archive, sheet):
        if sheet not in ink_of:
            ink_of[sheet] = np.asarray(Image.open(io.BytesIO(
                archive.read(f"{sheet}/BINARY.png"))).convert("L")) < 128
        return ink_of[sheet]

    with zipfile.ZipFile(omr_path) as archive:
        # 8vb under the bottom staff. A courtesy signature after the last
        # barline is a stack of the project and no bar of the result.
        exported, project = _systems(root), _project_systems(Path(omr_path))
        halfway: dict[tuple, tuple] = {}
        key = lambda sy: (sy.sheet, sy.staff_tops[0] if sy.staff_tops else None)
        for a, b in zip(project, project[1:]):
            if a.sheet == b.sheet and a.staff_tops and b.staff_tops:
                low, high = a.staff_tops[-1] + 4 * a.il, b.staff_tops[0]
                halfway[key(a)] = halfway.get(key(a), (None, None, None, None))[:2] + (
                    (low + high) / 2, high)
                halfway[key(b)] = ((low + high) / 2, low, None, None)
        for measures, ps in zip(exported, project) if len(exported) == len(project) else []:
            bars = [(float(st.get("left")), float(st.get("right")))
                    for st in ps.system.findall("stack") if st.get("special") != "CAUTIONARY"]
            if len(ps.staff_ids) < 2 or len(bars) != len(measures):
                continue
            placed += _place_low_ottavas(
                measures, ps, bars, find_ottavas(ink(archive, ps.sheet), ps, below=True,
                                                 limit=halfway.get(key(ps), (None,) * 4)[2],
                                                 edge=halfway.get(key(ps), (None,) * 4)[3]))
        for measures, ps in pairs:
            if len(ps.staff_ids) < 2:
                continue
            ink(archive, ps.sheet)
            tenth = ps.il / 10
            spans = find_ottavas(ink_of[ps.sheet], ps,
                                 limit=halfway.get(key(ps), (None,) * 4)[0],
                                 edge=halfway.get(key(ps), (None,) * 4)[1])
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
    if placed or dropped:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return placed


def _place_low_ottavas(measures, ps: _ProjectSystem, bars: list, spans: list) -> int:
    """Write each 8vb bracket printed under a grand staff's bottom staff:
    the notes of that staff between its 8 and its hook sound an octave
    lower than printed, so each goes down an octave under an
    <octave-shift type="up"> ("printed an octave above where it sounds").
    `bars` are the page x of each measure. Returns brackets written."""
    staff = str(len(ps.staff_ids))
    tenth = ps.il / 10
    placed = 0
    for start, end in spans:
        under = []
        for k, measure in enumerate(measures):
            left = bars[k][0]
            for note in measure.findall("note"):
                try:
                    x = left + float(note.get("default-x")) * tenth
                except (TypeError, ValueError):
                    continue
                if (note.find("pitch") is not None and _note_staff(note) == staff
                        and start - 0.5 * ps.il <= x <= end + 0.5 * ps.il):
                    under.append((measure, note))
        if not under:
            continue
        for _, note in under:
            octave = note.find("pitch/octave")
            octave.text = str(int(octave.text) - 1)
        (first_measure, first), (last_measure, last) = under[0], under[-1]
        voice = (first.findtext("voice") or "").strip() or None
        first_measure.insert(list(first_measure).index(first),
                             _octave_shift("up", voice, staff))
        children = list(last_measure)
        at = children.index(last) + 1
        while at < len(children) and children[at].tag == "note" \
                and children[at].find("chord") is not None:
            at += 1
        last_measure.insert(at, _octave_shift("stop", voice, staff))
        placed += 1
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

    def under(note) -> bool:
        x = x_of(note)
        return x is None or any(a - 0.5 * il <= x <= b + 0.5 * il for a, b in spans)

    notes = measure.findall("note")
    by_voice: dict[str, list] = {}
    for note in notes:
        by_voice.setdefault((note.findtext("voice") or "1").strip(), []).append(note)
    for voice, members in list(by_voice.items()):
        staffs = {_note_staff(n) for n in members}
        if staffs != {"1", "2"} or voice in ("1", "2", "3", "4"):
            continue
        # A lower-staff note under a bracket stays in its voice. When those
        # notes all come after the voice's last upper-staff note (a run that
        # ends on a lower-staff note held under the next bracket), the run
        # before them is renumbered alone: the cursor does not move, so the
        # tail keeps its time in the old voice.
        upper_last = max(i for i, n in enumerate(members) if _note_staff(n) == "1")
        held = [i for i, n in enumerate(members) if _note_staff(n) == "2" and under(n)]
        if held and min(held) <= upper_last:
            continue
        run = members[:min(held)] if held else members
        free = [v for v in ("1", "2", "3", "4") if v not in by_voice]
        if not free:
            continue
        stop = members[min(held)] if held else None
        for el in measure:
            if el is stop:
                break
            if el.tag in ("note", "direction", "forward"):
                v = el.find("voice")
                if v is not None and (v.text or "").strip() == voice:
                    v.text = free[0]
        by_voice[free[0]] = run


_OTTAVA_TEXT = re.compile(r"\s*8\s*v?a\.?\s*", re.I)
# The engine's reading of a bracket's own label, in a bar that carries the
# bracket: "8m", "(8m)", "(80a)" for the small italic 8va of Danzon.
_OTTAVA_MISREAD = re.compile(r"\s*\(?\s*(?:8\d?|1\d)\s*[a-z]{1,2}\s*\)?\.?\s*", re.I)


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
            if words and all(_OTTAVA_TEXT.fullmatch(w) or _OTTAVA_MISREAD.fullmatch(w)
                             for w in words):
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
    return _fill_from_homr(result_path, homr_path, lost=False)


def fill_lost_bars_from_homr(result_path: Path, homr_path: Path | None) -> int:
    """Write homr's reading into a bar the export lost (the "?" bar of
    silence `grand_staff.repair_bars` put back), under the rule
    `fill_empty_staves_from_homr` uses for a bar Audiveris left empty: the
    two bars around it are trusted pairs whose homr bars are the lost bar's
    homr bar's own neighbours, and every staff takes one voice exactly as
    long as the bar. A bar is filled whole or not at all; a filled bar
    loses its "?" and its rests, an unfilled one keeps them. Ties homr
    marks into the bar from the bar before are written on both sides.
    Returns notes written."""
    return _fill_from_homr(result_path, homr_path, lost=True)


def fill_unread_run_from_homr(result_path: Path, homr_path: Path | None) -> int:
    """In a part of one staff, write homr's reading into a run of bars the
    export holds nothing for: bars with no note at all and "?" bars put
    back at a line's end. Audiveris drops a row of whole notes this way
    (it reads each as nothing), and homr reads them.

    The run is counted from a bar next to it that both engines read notes
    in: homr's bars from that bar's partner on are the run's, one for one.
    The bars on both sides must agree (the same pitches, or silence in
    both), and each homr bar must be one voice of notes exactly as long as
    the bar. A run is filled whole or not at
    all. Returns notes written."""
    if homr_path is None or not Path(homr_path).exists():
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    base_part = root.find("part")
    sec_part = ET.parse(homr_path).getroot().find("part")
    if base_part is None or sec_part is None or len(root.findall("part")) != 1:
        return 0
    if {(a.findtext("staves") or "").strip()
            for a in base_part.iter("attributes")} - {"", "1"}:
        return 0
    base, sec = base_part.findall("measure"), sec_part.findall("measure")
    pairs = _pair_bars(base, sec)
    base_meter, sec_meter = _meters(base_part), _meters(sec_part)
    clefs = _clefs_by_measure(base_part)

    def unread(m) -> bool:
        return not m.findall("note") or _is_lost_bar(m)

    def silent(m) -> bool:
        notes = m.findall("note")
        return bool(notes) and all(n.find("rest") is not None for n in notes)

    def agree(i: int, j: int) -> bool:
        if not 0 <= i < len(base) or not 0 <= j < len(sec):
            return False
        ours, theirs = _staff_pitches(base[i], "1"), _staff_pitches(sec[j], "1")
        if ours or theirs:
            return ours == theirs
        return silent(base[i]) and silent(sec[j])

    def pitched(i: int) -> bool:
        return 0 <= i < len(base) and bool(_staff_pitches(base[i], "1"))

    written, i = 0, 0
    filled: dict[tuple[int, str], int] = {}
    held: dict[int, int] = {}
    while i < len(base):
        if not unread(base[i]):
            i += 1
            continue
        start = i
        while i < len(base) and unread(base[i]):
            i += 1
        # counted from a neighbour both engines read notes in
        if pitched(i) and pairs.get(i) is not None:
            first = pairs[i] - (i - start)
        elif pitched(start - 1) and pairs.get(start - 1) is not None:
            first = pairs[start - 1] + 1
        else:
            continue
        if not agree(start - 1, first - 1) or not agree(i, first + i - start):
            continue
        plan = []
        for k in range(start, i):
            theirs = sec[first + k - start]
            notes = _staff_notes(theirs, "1")
            scale = Fraction(base_meter[id(base[k])][0], sec_meter[id(theirs)][0])
            clef = clefs[id(base[k])].get("1")
            if (not notes or any(n.find("pitch") is None for n in notes)
                    or clef is None or not all(_on_or_near(n, clef) for n in notes)
                    or not _fills_bar(notes, _bar_length(base_meter[id(base[k])]) / scale)
                    or any((_duration(n) * scale).denominator != 1 for n in notes)):
                plan = None
                break
            plan.append((k, first + k - start, scale))
        if not plan:
            continue
        held.update({start - 1: first - 1, i: first + i - start})
        for k, j, scale in plan:
            if _is_lost_bar(base[k]):
                _clear_lost_bar(base[k])
            copied = _copy_staff(base[k], sec[j], "1", scale)
            if copied:
                filled[(k, "1")] = j
                held[k] = j
                written += copied
    # homr writes a tie as a slur: ties are written, the slurs dropped
    _tie_into(base, sec, filled, held)
    _tie_across(base, sec, filled, held)
    _close_copied_ties(base, filled)
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


def _is_lost_bar(measure) -> bool:
    """A "?" bar of silence put in for a bar the export lost."""
    words = [(w.text or "").strip() for w in measure.iter("words")]
    notes = measure.findall("note")
    return (words == ["?"] and bool(notes)
            and all(n.find("rest") is not None for n in notes))


def _is_short(measure, staff: str, bar: Fraction) -> bool:
    """The staff's notes and rests, every voice together, do not reach the
    length of the bar: part of what is printed there was not read."""
    notes = [n for n in _staff_notes(measure, staff) if not _is_slash(n)]
    total = sum(_duration(n) for n in notes
                if n.find("chord") is None and n.find("grace") is None)
    return bool(notes) and total < bar


def _replace_staff(base, sec, staff: str, scale: Fraction) -> int:
    """Put homr's reading of `staff` where the base bar's own notes for it
    stand. Done only when those notes are one unbroken block that starts on
    the bar's first beat; the time the rest of the bar is counted from is
    kept by a backup or forward after the block."""
    import copy
    own = _staff_notes(base, staff)
    children = list(base)
    first, last = children.index(own[0]), children.index(own[-1])
    block = children[first:last + 1]
    if any(el.tag in ("backup", "forward") or (el.tag == "note" and el not in own)
           for el in block):
        return 0
    start = {id(el): at for el, at in _timeline(base)}.get(id(own[0]))
    if start != 0:
        return 0
    old_end = sum(_duration(n) for n in own
                  if n.find("chord") is None and n.find("grace") is None)
    copies, new_end = [], Fraction(0)
    for n in _staff_notes(sec, staff):
        c = copy.deepcopy(n)
        value = _duration(n) * scale
        if value.denominator != 1:
            return 0
        if c.find("duration") is not None:
            c.find("duration").text = str(int(value))
        if n.find("chord") is None and n.find("grace") is None:
            new_end += value
        copies.append(c)
    voice = own[0].findtext("voice")
    for c in copies:
        if voice and c.find("voice") is not None:
            c.find("voice").text = voice
    for n in own:
        base.remove(n)
    at = first
    for c in copies:
        base.insert(at, c)
        at += 1
    follows = any(el.tag in ("note", "backup", "forward") for el in list(base)[at:])
    if new_end != old_end and follows:
        step = ET.Element("backup" if new_end > old_end else "forward")
        ET.SubElement(step, "duration").text = str(int(abs(new_end - old_end)))
        base.insert(at + sum(1 for el in block if el not in own), step)
    return len(copies)


def _is_slash(note) -> bool:
    return (note.findtext("notehead") or "").strip() == "slash"


def _is_placeholder(measure) -> bool:
    """A bar that carries the "?" of a bar the export lost."""
    return any((w.text or "").strip() == "?" for w in measure.iter("words"))


def _clear_placeholder(measure, staves: list[str]) -> None:
    """Take the stand-in rests of `staves` out of a "?" bar that is about
    to be filled, the backup that led to them, and the "?" itself when no
    stand-in rest is left."""
    for el in list(measure):
        if el.tag == "note" and el.find("rest") is not None and _note_staff(el) in staves:
            measure.remove(el)
    timed = [el for el in measure if el.tag in ("note", "backup", "forward")]
    while timed and timed[-1].tag in ("backup", "forward"):
        measure.remove(timed.pop())
    if not any(n.find("rest") is not None for n in measure.findall("note")):
        for el in list(measure):
            if el.tag == "direction" and [(w.text or "").strip()
                                          for w in el.iter("words")] == ["?"]:
                measure.remove(el)


def _clear_lost_bar(measure) -> None:
    for el in list(measure):
        if el.tag in ("note", "backup", "forward") or (
                el.tag == "direction" and [(w.text or "").strip()
                                           for w in el.iter("words")] == ["?"]):
            measure.remove(el)


def _pair_bars(base, sec) -> dict[int, int]:
    """Pair the bars of two readings of a two-staff part, staff by staff.

    A bar where one engine lost a hand still agrees with the other engine
    on the hand it did read, and that is exactly the bar a fill is for; an
    alignment on whole-bar agreement drops it and, in a passage with many
    such bars, loses its place. So the longest in-order pairing is taken
    where a pair scores one for each staff whose pitches agree; of equal
    pairings the one that pairs earliest is kept, which holds a repeated
    figure to its first bar. Bars left unpaired between two pairs the same
    distance apart are paired at that distance too: nothing was gained or
    lost between them, and that is how silent bars find their partners."""
    def signature(m):
        return [tuple(_staff_pitches(m, s)) for s in ("1", "2")]

    a, b = [signature(m) for m in base], [signature(m) for m in sec]

    def score(x, y) -> int:
        return sum(1 for p, q in zip(x, y) if p and p == q)

    n, m = len(a), len(b)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, below = best[i], best[i + 1]
        for j in range(m - 1, -1, -1):
            gain = score(a[i], b[j])
            row[j] = max(below[j], row[j + 1], below[j + 1] + gain if gain else 0)
    pairs: dict[int, int] = {}
    i = j = 0
    while i < n and j < m:
        gain = score(a[i], b[j])
        if gain and best[i][j] == best[i + 1][j + 1] + gain:
            pairs[i] = j
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j + 1]:
            # neither bar is needed: step over both, so the readings stay
            # the same distance apart across a bar they disagree on
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    known = sorted(pairs)
    for lo, hi in zip(known, known[1:]):
        if pairs[hi] - hi == pairs[lo] - lo:
            for k in range(lo + 1, hi):
                pairs[k] = k + pairs[lo] - lo
    return pairs


def _fill_from_homr(result_path: Path, homr_path: Path | None, lost: bool) -> int:
    if homr_path is None or not Path(homr_path).exists():
        return 0
    tree = ET.parse(result_path)
    base_part = tree.getroot().find("part")
    sec_part = ET.parse(homr_path).getroot().find("part")
    if base_part is None or sec_part is None or len(tree.getroot().findall("part")) != 1:
        return 0
    staves = {(a.findtext("staves") or "").strip() for a in base_part.iter("attributes")}
    # a part of one staff has no other hand to pair its bars by, so only a
    # lost bar is filled there: the bar between two bars both engines agree on
    if "2" in staves:
        staff_names = ["1", "2"]
    elif lost and staves <= {"", "1"}:
        staff_names = ["1"]
    else:
        return 0
    base, sec = base_part.findall("measure"), sec_part.findall("measure")
    pairs = _pair_bars(base, sec)
    base_meter, sec_meter = _meters(base_part), _meters(sec_part)
    clefs = _clefs_by_measure(base_part)
    filled: dict[tuple[int, str], int] = {}

    def read_staves(m) -> list[str]:
        """The staves a bar holds a reading for. Slashes say "play the
        chord", not what is printed on the other staff, and the rests of a
        "?" bar were put in for a bar nobody read: neither is a reading."""
        unread = _is_placeholder(m)
        return [s for s in staff_names
                if any(not _is_slash(n) and not (unread and n.find("rest") is not None)
                       for n in _staff_notes(m, s))]

    def slashed(m) -> list[str]:
        return [s for s in staff_names if any(_is_slash(n) for n in _staff_notes(m, s))]

    def trusted(i: int) -> bool:
        j = pairs.get(i)
        if j is None:
            return False
        read = read_staves(base[i])
        return bool(read) and all(_staff_pitches(base[i], s) == _staff_pitches(sec[j], s)
                                  for s in read)

    trust = {i: not _is_lost_bar(base[i]) and trusted(i) for i in pairs}

    def between_trusted(i: int) -> bool:
        """The pairing does not shift from the last trusted bar before `i`
        to the first one after it: every bar from one to the other is
        paired with the homr bar the same number of bars away."""
        shift = pairs[i] - i
        for step in (-1, 1):
            k = i + step
            while pairs.get(k) is not None and pairs[k] - k == shift and not trust[k]:
                k += step
            if pairs.get(k) is None or pairs[k] - k != shift:
                return False
        return True

    written = 0
    for i, j in sorted(pairs.items()):
        if lost != _is_lost_bar(base[i]):
            continue
        read = [] if lost else read_staves(base[i])
        b_div = base_meter[id(base[i])]
        s_div = sec_meter[id(sec[j])]
        scale = Fraction(b_div[0], s_div[0])
        # homr keeps one metre for a whole page, so its bar is measured
        # against the base bar's length, not against homr's own metre
        length = _bar_length(b_div) / scale
        # a staff whose own notes stop short of the bar was read in part;
        # homr's full reading replaces it wherever the pairing holds still
        short = [] if lost else [s for s in read
                                 if _is_short(base[i], s, _bar_length(b_div))]
        if short and not between_trusted(i):
            short = []
        if short:
            pass
        elif read:
            if not trust[i]:
                continue
        elif lost or not slashed(base[i]):
            if not (trust.get(i - 1) and trust.get(i + 1)
                    and pairs.get(i - 1) == j - 1 and pairs.get(i + 1) == j + 1):
                continue
        elif not between_trusted(i):
            # a slash bar: its other staff can be filled anywhere in a run
            # of slash bars, as far as the pairing holds still around it
            continue
        usable = []
        for staff in staff_names:
            if (staff in read and staff not in short) or (
                    not lost and staff in slashed(base[i])):
                continue
            notes = _staff_notes(sec[j], staff)
            if not notes or any(n.find("pitch") is None for n in notes):
                continue
            clef = clefs[id(base[i])].get(staff)
            if clef is None or not all(_on_or_near(n, clef) for n in notes):
                continue
            if not _fills_bar(notes, length):
                continue
            if any((_duration(n) * scale).denominator != 1 for n in notes):
                continue
            usable.append(staff)
        if lost:
            # whole or not at all: a half-filled "?" bar would hide the
            # staff that is still missing
            if usable != staff_names:
                continue
            _clear_lost_bar(base[i])
        if usable and not lost and _is_placeholder(base[i]):
            _clear_placeholder(base[i], usable)
        for staff in usable:
            if staff in short:
                count = _replace_staff(base[i], sec[j], staff, scale)
            else:
                count = _copy_staff(base[i], sec[j], staff, scale)
            if count:
                filled[(i, staff)] = j
                written += count
    _tie_into(base, sec, filled, pairs)
    _tie_across(base, sec, filled, pairs)
    _close_copied_ties(base, filled)
    if written:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return written


# A note homr puts on a staff Audiveris saw empty is taken only within this
# many steps of the staff's middle line: the staff, four ledger lines, and
# the note that hangs from the fourth (a bass octave down to E1 is printed).
_NEAR_STAFF_STEPS = 13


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


def _slur_chord(sec_bar, staff: str, note, kind: str) -> list:
    """The pitch keys a homr slur `kind` on `note` ties: the note alone, or,
    when the slur sits on one note of a chord, that whole chord."""
    notes = _staff_notes(sec_bar, staff)
    k = notes.index(note)
    start = k
    while start > 0 and notes[start].find("chord") is not None:
        start -= 1
    end = k + 1
    while end < len(notes) and notes[end].find("chord") is not None:
        end += 1
    return [_pitch_key(n) for n in notes[start:end] if n.find("pitch") is not None]


def _tie_into(base, sec, filled: dict, pairs: dict) -> None:
    """A copied bar's first notes that homr ties from its bar before (a slur
    that stops on them and starts on the same pitches there) are tied from
    the notes of those pitches that close our bar before on that staff.
    homr puts one slur on a chord: it ties the whole chord only when the
    two chords hold the same pitches."""
    def slurs(note, kind):
        return [x for x in note.iter("slur") if x.get("type") == kind]

    for (i, staff), j in filled.items():
        if i < 1 or pairs.get(i - 1) != j - 1 or (i - 1, staff) in filled:
            continue
        stopped = None
        for n in _staff_notes(sec[j], staff):
            if slurs(n, "stop"):
                stopped = _slur_chord(sec[j], staff, n, "stop")
                break
        started = None
        for n in _staff_notes(sec[j - 1], staff):
            if slurs(n, "start"):
                started = _slur_chord(sec[j - 1], staff, n, "start")
        if not stopped or not started or sorted(stopped) != sorted(started):
            continue
        keys = set(stopped)
        before = [(n, onset) for n, onset in _timeline(base[i - 1])
                  if n.tag == "note" and _note_staff(n) == staff
                  and n.find("grace") is None]
        end = max((onset + _duration(n) for n, onset in before), default=0)
        closing = [n for n, onset in before
                   if n.find("pitch") is not None and onset + _duration(n) == end]
        opening = [n for n, onset in _timeline(base[i])
                   if n.tag == "note" and onset == 0 and _note_staff(n) == staff
                   and n.find("pitch") is not None]
        if sorted(_pitch_key(n) for n in closing) != sorted(keys):
            continue
        for later in opening:
            key = _pitch_key(later)
            if key not in keys:
                continue
            for earlier in closing:
                if _pitch_key(earlier) == key:
                    _add_tie(earlier, "start")
                    _add_tie(later, "stop")
                    break


def _remove_tie(note, kind: str) -> None:
    for tie in [t for t in note.findall("tie") if t.get("type") == kind]:
        note.remove(tie)
    for notations in note.findall("notations"):
        for tied in [t for t in notations.findall("tied") if t.get("type") == kind]:
            notations.remove(tied)
        if not len(notations):
            note.remove(notations)


def _close_copied_ties(base, filled: dict) -> None:
    """homr also writes a tie as a tie. A copied note brings its end of one
    along; the other end is on a note the copy did not touch. That note is
    given its end when it has the same pitch and touches the bar line from
    the other side; a copied end with no such note is taken off."""
    def has(note, kind):
        return any(t.get("type") == kind for t in note.findall("tie"))

    def edge(i: int, staff: str, closing: bool) -> list:
        if not 0 <= i < len(base):
            return []
        timed = [(n, onset) for n, onset in _timeline(base[i])
                 if n.tag == "note" and _note_staff(n) == staff
                 and n.find("grace") is None]
        end = max((onset + _duration(n) for n, onset in timed), default=0)
        return [n for n, onset in timed if n.find("pitch") is not None
                and (onset + _duration(n) == end if closing else onset == 0)]

    for (i, staff) in filled:
        for kind, other_kind, j, closing in (("stop", "start", i - 1, True),
                                             ("start", "stop", i + 1, False)):
            mine = [n for n in edge(i, staff, not closing) if has(n, kind)]
            others = edge(j, staff, closing)
            for note in mine:
                match = [o for o in others if _pitch_key(o) == _pitch_key(note)]
                if match:
                    _add_tie(match[0], other_kind)
                else:
                    _remove_tie(note, kind)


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
