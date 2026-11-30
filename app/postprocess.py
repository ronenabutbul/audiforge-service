"""Shared MusicXML post-processing: homr normalizers + engine fusion.

Used by the production service (app/main.py) and the local bench
(local_bench/run_bench.py) so both run the identical pipeline.

Normalizers (homr output):
- slurs_to_ties: homr draws ties as slurs; adjacent same-pitch slur = tie.
- sort_chords: homr serializes ~1/3 of chords top-note-first; publishers and
  other engines write bottom-first.
- expand_multirests: homr leaves a multirest as ONE empty measure carrying
  <multiple-rest>N; expand to N rest measures, count kept on the first.

Fusion (graft_features): homr reads notes best; Audiveris reads text,
dynamics and volta brackets. Align measures by pitch signature and copy
Audiveris <direction> features and repeat/ending barlines into the homr
result.
"""

from __future__ import annotations

import copy
import re
from fractions import Fraction
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

_STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Direction-type children worth grafting from Audiveris onto homr's notes.
FUSION_DIRECTION_TAGS = ("dynamics", "wedge", "words", "metronome", "rehearsal",
                         "segno", "coda")

# Measured over the bench corpus: real vocal parts carry syllables on
# 67-77% of their measures, every instrumental part on 14% or less (one
# outlier at 33%). The classes do not overlap, so the midpoint is safe.
LYRIC_COVERAGE_MIN = 0.5

# Coverage is a ratio, so it weakens on a short input: a truncated 8-bar
# Audiveris fragment carrying 4 bars of footer text reads as 50%. A sung
# line also runs under consecutive bars (21 and 22 in the corpus), which
# furniture in a fragment cannot. Kept far below those two so a vocal part
# Audiveris read patchily still qualifies. Run length is a second lock,
# never a replacement: the corpus's worst offender (a percussion part with
# 182 OCR'd syllables) has the longest run of any score, 24.
LYRIC_RUN_MIN = 4

# The two time symbols that state something about the printed page. The
# rest of the MusicXML vocabulary ("normal", "single-number", note glyphs)
# is engraver preference, not a reading of the source.
PAGE_TIME_SYMBOLS = ("common", "cut")


def _pitch_key(note) -> str | None:
    p = note.find("pitch")
    if p is None:
        return None
    return (f"{p.findtext('step')}{p.findtext('alter') or ''}"
            f"{p.findtext('octave')}")


def _semitone(note) -> int:
    p = note.find("pitch")
    return (int(p.findtext("octave")) * 12
            + _STEP_SEMITONES[p.findtext("step")]
            + int(p.findtext("alter") or 0))


def measure_signature(measure) -> tuple:
    sig = []
    for note in measure.findall("note"):
        p = note.find("pitch")
        if p is not None:
            sig.append((p.findtext("step"), p.findtext("alter"),
                        p.findtext("octave")))
            continue
        u = note.find("unpitched")
        if u is not None:
            sig.append(("U" + (u.findtext("display-step") or ""), None,
                        u.findtext("display-octave")))
    return tuple(sig)


# --------------------------------------------------------------------------- #
# homr normalizers. Each takes a MusicXML path, edits in place, returns a
# count of changes.
# --------------------------------------------------------------------------- #

def slurs_to_ties(result_path: Path) -> int:
    """A slur whose start and stop are adjacent same-pitch notes is a tie."""
    tree = ET.parse(result_path)
    converted = 0
    for part in tree.getroot().findall("part"):
        notes = [n for m in part.findall("measure") for n in m.findall("note")
                 if n.find("grace") is None]
        open_slurs = {}
        for idx, note in enumerate(notes):
            notations = note.find("notations")
            if notations is None:
                continue
            for slur in list(notations.findall("slur")):
                typ, num = slur.get("type"), slur.get("number", "1")
                if typ == "start":
                    open_slurs[num] = (idx, note, notations, slur)
                elif typ == "stop" and num in open_slurs:
                    s_idx, s_note, s_notations, s_slur = open_slurs.pop(num)
                    key = _pitch_key(s_note)
                    if idx != s_idx + 1 or key is None or key != _pitch_key(note):
                        continue
                    for n, nots, sl, t in ((s_note, s_notations, s_slur, "start"),
                                           (note, notations, slur, "stop")):
                        nots.remove(sl)
                        tie = ET.Element("tie", type=t)
                        # <tie> must directly follow <duration> per the schema.
                        children = list(n)
                        dur_at = next(i for i, c in enumerate(children)
                                      if c.tag == "duration")
                        n.insert(dur_at + 1, tie)
                        ET.SubElement(nots, "tied", type=t)
                    converted += 1
    if converted:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return converted


def sort_chords(result_path: Path) -> int:
    """Reorder chord groups ascending, keeping <chord/> on all but the first."""
    tree = ET.parse(result_path)
    reordered = 0
    for part in tree.getroot().findall("part"):
        for measure in part.findall("measure"):
            children = list(measure)
            group = []  # indices into children of the current chord group
            groups = []
            for i, el in enumerate(children):
                if el.tag != "note" or el.find("pitch") is None:
                    group = []
                    continue
                if el.find("chord") is not None and group:
                    group.append(i)
                else:
                    group = [i]
                    groups.append(group)
            for g in groups:
                if len(g) < 2:
                    continue
                notes = [children[i] for i in g]
                ordered = sorted(notes, key=_semitone)
                if ordered == notes:
                    continue
                for note in ordered:
                    for marker in note.findall("chord"):
                        note.remove(marker)
                for note in ordered[1:]:
                    note.insert(0, ET.Element("chord"))
                for note in notes:
                    measure.remove(note)
                for offset, note in enumerate(ordered):
                    measure.insert(g[0] + offset, note)
                reordered += 1
    if reordered:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return reordered


def expand_multirests(result_path: Path) -> int:
    """Expand <multiple-rest>N measures to N rest measures, renumbering."""
    tree = ET.parse(result_path)
    added = 0
    for part in tree.getroot().findall("part"):
        divisions, beats, beat_type = 1, 4, 4
        for measure in list(part.findall("measure")):
            attrs = measure.find("attributes")
            if attrs is not None:
                divisions = int(attrs.findtext("divisions") or divisions)
                time = attrs.find("time")
                if time is not None:
                    beats = int(time.findtext("beats") or beats)
                    beat_type = int(time.findtext("beat-type") or beat_type)
            mr = measure.find(".//multiple-rest")
            if mr is None or not (mr.text or "").strip().isdigit():
                continue
            # homr writes a rest of N bars as ONE empty measure carrying
            # the marker. The standard encoding (Audiveris's, and this
            # function's own output) is the marker on a measure that rests
            # its bar, with the other N-1 bars after it. Only the empty
            # form is condensed; expanding the standard one again would
            # count the rest twice, so a second pass changes nothing.
            if measure.find("note") is not None:
                continue
            count = int(mr.text)
            measure_dur = divisions * beats * 4 // beat_type
            note = ET.SubElement(measure, "note")
            ET.SubElement(note, "rest", measure="yes")
            ET.SubElement(note, "duration").text = str(measure_dur)
            at = list(part).index(measure)
            for k in range(count - 1):
                extra = ET.Element("measure")
                note = ET.SubElement(extra, "note")
                ET.SubElement(note, "rest", measure="yes")
                ET.SubElement(note, "duration").text = str(measure_dur)
                part.insert(at + 1 + k, extra)
                added += 1
        for number, measure in enumerate(part.findall("measure"), start=1):
            measure.set("number", str(number))
    if added:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return added


def _beat_length(divisions: int, beats: int, beat_type: int) -> int:
    """Duration units per beam group. Simple meters beam by the beat;
    compound ones (6/8, 9/8, 12/8) by the dotted beat, three eighths."""
    if beat_type == 8 and beats % 3 == 0:
        return divisions * 3 // 2
    return divisions * 4 // beat_type


def _beam_level(duration: int, divisions: int) -> int:
    """Beams a note needs: one for an eighth, two for a sixteenth..."""
    level, unit = 0, divisions
    while duration < unit and level < 4:
        unit //= 2
        level += 1
    return level


def _set_beams(note, marks: dict[int, str]) -> None:
    for old in note.findall("beam"):
        note.remove(old)
    # <beam> precedes <notations> and <lyric> in the schema.
    tail = next((i for i, c in enumerate(note)
                 if c.tag in ("notations", "lyric", "play")), len(note))
    for number in sorted(marks):
        el = ET.Element("beam", number=str(number))
        el.text = marks[number]
        note.insert(tail, el)
        tail += 1


_BEAM_LEVEL_OF_TYPE = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}


def beam_by_beat(result_path: Path) -> int:
    """Join eighths and shorter into beamed groups, one group per beat.

    homr writes every note with its own flag, and a page of flagged
    eighths reads nothing like the beamed page it came from - the eye
    parses rhythm by the beams. The grouping follows the time signature,
    which is what an engraver does too: within a beat the notes join, a
    rest or a beat boundary breaks the group. Returns notes beamed."""
    tree = ET.parse(result_path)
    beamed = 0
    for part in tree.getroot().findall("part"):
        divisions, beats, beat_type = 1, 4, 4
        for measure in part.findall("measure"):
            for attrs in measure.findall("attributes"):
                divisions = int(attrs.findtext("divisions") or divisions)
                time = attrs.find("time")
                if time is not None:
                    beats = int(time.findtext("beats") or beats)
                    beat_type = int(time.findtext("beat-type") or beat_type)
            beat = max(_beat_length(divisions, beats, beat_type), 1)
            # In 4/4 an engraver joins four eighths across the half-bar;
            # the beat still breaks the sixteenth beams underneath.
            span = beat * 2 if (beats, beat_type) == (4, 4) else beat

            groups, group, position, span_index = [], [], 0, 0
            def close():
                nonlocal group
                if len(group) >= 2:
                    groups.append(group)
                group = []
            for el in measure:
                if el.tag == "backup":
                    position -= int(el.findtext("duration") or 0)
                    close()
                    continue
                if el.tag == "forward":
                    position += int(el.findtext("duration") or 0)
                    close()
                    continue
                if el.tag != "note":
                    continue
                if el.find("chord") is not None:
                    continue  # rides on the note before it
                duration = int(el.findtext("duration") or 0)
                if el.find("grace") is not None:
                    continue
                level = _beam_level(duration, divisions)
                # The printed value decides, not the length: a quarter in
                # a triplet lasts two thirds of a quarter and is still a
                # quarter, and a renderer refuses a beam on it.
                note_type = el.findtext("type")
                if note_type in ("quarter", "half", "whole", "breve", "long"):
                    level = 0
                elif note_type in _BEAM_LEVEL_OF_TYPE:
                    level = _BEAM_LEVEL_OF_TYPE[note_type]
                is_rest = el.find("rest") is not None
                if position // span != span_index:
                    close()
                    span_index = position // span
                if is_rest or level == 0:
                    close()
                else:
                    group.append((el, level, position // beat))
                position += duration
            close()

            for group in groups:
                n = len(group)
                for i, (note, level, beat_no) in enumerate(group):
                    marks = {}
                    for number in range(1, level + 1):
                        # The primary beam runs the whole group; every
                        # further beam stops at the beat.
                        same_beat = lambda j: number == 1 or group[j][2] == beat_no
                        before = i > 0 and group[i - 1][1] >= number and same_beat(i - 1)
                        after = i < n - 1 and group[i + 1][1] >= number and same_beat(i + 1)
                        if before and after:
                            marks[number] = "continue"
                        elif after:
                            marks[number] = "begin"
                        elif before:
                            marks[number] = "end"
                        else:
                            # A lone sixteenth among eighths: a hook.
                            marks[number] = "forward hook" if i < n - 1 else "backward hook"
                    _set_beams(note, marks)
                    beamed += 1
    if beamed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return beamed


def drop_phantom_clef_changes(result_path: Path) -> int:
    """Remove clef and key changes an engine invented for a rest.

    homr can put a bass clef and a new key on a silent bar of a clarinet
    part and change them again before anything sounds. A change that
    governs no sounding note is not a reading of the page: real changes
    are printed for the notes that follow. Its reverting declaration is
    then a change to what is already in force, which a renderer draws as
    a courtesy clef that splits a multirest; those go too. A fermata on
    a silent bar with silence on both sides of it is the same kind of
    invention. A measure may carry several <attributes> elements (homr
    writes divisions in one and the clef in another), so all are read.
    Returns elements removed."""
    tree = ET.parse(result_path)
    removed = 0

    def value(el) -> str:
        return "".join(f"{c.tag}={c.text}" for c in el)

    # A clef belongs to one staff of a grand staff (its `number`): the
    # lower staff's treble clef is not a repeat of the upper staff's.
    def changes(measure, tag):
        return [(attrs, el) for attrs in measure.findall("attributes")
                for el in attrs.findall(tag)]

    def staff_of(el):
        return el.get("number")

    def sounds_on(note, staff) -> bool:
        return note.find("rest") is None and (
            staff is None or (note.findtext("staff") or "1").strip() == staff)

    def tidy(measure):
        for attrs in list(measure.findall("attributes")):
            if len(attrs) == 0:
                measure.remove(attrs)

    for part in tree.getroot().findall("part"):
        measures = part.findall("measure")
        silent = [bool(m.findall("note")) and all(
            n.find("rest") is not None for n in m.findall("note")) for m in measures]

        # 1. a change on a silent bar that governs no sounding note
        for tag in ("clef", "key"):
            for i, measure in enumerate(measures):
                if i == 0 or not silent[i]:
                    continue
                for attrs, change in changes(measure, tag):
                    staff = staff_of(change)
                    governs = False
                    for later in measures[i + 1:]:
                        if any(staff_of(c) == staff for _, c in changes(later, tag)):
                            break
                        if any(sounds_on(n, staff) for n in later.findall("note")):
                            governs = True
                            break
                    if not governs:
                        attrs.remove(change)
                        removed += 1
                tidy(measure)

        # 2. a declaration of what is already in force (on every staff it
        # is for: a key for both staves after one for staff 2 alone is
        # news to staff 1)
        for tag in ("clef", "key"):
            current: dict = {}
            for i, measure in enumerate(measures):
                for attrs, change in changes(measure, tag):
                    staff, v = change.get("number"), value(change)
                    if staff is None:
                        same = current.get(None) == v and all(c == v for c in current.values())
                    else:
                        same = current.get(staff, current.get(None)) == v
                    if i > 0 and same:
                        attrs.remove(change)
                        removed += 1
                    elif staff is None:
                        current = {None: v}
                    else:
                        current[staff] = v
                tidy(measure)

        # 3. a hold inside silence
        for i, measure in enumerate(measures):
            # Only INSIDE a run of silence: a held whole rest right
            # before a multirest is a printed idiom ("hold, then count"),
            # and that bar has music before it.
            if (silent[i] and 0 < i and silent[i - 1]
                    and i + 1 < len(measures) and silent[i + 1]):
                for note in measure.findall("note"):
                    for notations in list(note.findall("notations")):
                        for fermata in notations.findall("fermata"):
                            notations.remove(fermata)
                            removed += 1
                        if len(notations) == 0:
                            note.remove(notations)
    if removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return removed


def normalize_homr(result_path: Path) -> tuple[int, int, int]:
    """The full homr normalizer chain. Returns per-normalizer change counts."""
    return (slurs_to_ties(result_path), sort_chords(result_path),
            expand_multirests(result_path))


# --------------------------------------------------------------------------- #
# Fusion.
# --------------------------------------------------------------------------- #

def graft_barlines(base_measures: list, bi: int, source_measure) -> int:
    """Copy repeat/ending barline structure from the source measure. homr
    reads repeat dots but never voltas; Audiveris reads both. Engines place
    the same repeat sign on different barlines (end of one measure vs start
    of the next), so a repeat is only grafted when neither the target measure
    nor its neighbors already carry one in that direction."""
    target_measure = base_measures[bi]

    def has_repeat(direction: str) -> bool:
        return any(
            r.get("direction") == direction
            for m in base_measures[max(bi - 1, 0):bi + 2]
            for r in m.iter("repeat"))

    grafted = 0
    for src_bar in source_measure.findall("barline"):
        repeat, ending = src_bar.find("repeat"), src_bar.find("ending")
        if repeat is not None and has_repeat(repeat.get("direction")):
            repeat = None
        if repeat is None and ending is None:
            continue
        location = src_bar.get("location", "right")
        own = next((b for b in target_measure.findall("barline")
                    if b.get("location", "right") == location), None)
        if own is None:
            own = ET.Element("barline", location=location)
            if location == "left":
                target_measure.insert(0, own)
            else:
                target_measure.append(own)
        for src_el in (repeat, ending):
            if src_el is not None and own.find(src_el.tag) is None:
                own.append(copy.deepcopy(src_el))
                grafted += 1
    return grafted


def _printed_numbers(measures) -> list[int]:
    """Printed measure number at each XML measure, advancing multirests by
    their count — the coordinate system rehearsal marks are anchored in."""
    numbers, n, skip = [], 1, 0
    for measure in measures:
        numbers.append(n)
        if skip:
            skip -= 1
            n += 1
            continue
        mr = measure.find(".//multiple-rest")
        if mr is not None and (mr.text or "").strip().isdigit():
            skip = int(mr.text) - 1
        n += 1
    return numbers


def graft_rehearsals_by_number(base_measures, sec_measures,
                               sec_numbers=None) -> int:
    """Rehearsal marks sit at section starts — usually right after
    multirests, where pitch alignment has nothing to align. Place them by
    printed measure number instead."""
    base_numbers = _printed_numbers(base_measures)
    if sec_numbers is None:
        sec_numbers = _printed_numbers(sec_measures)
    base_by_number = {}
    for i, n in enumerate(base_numbers):
        base_by_number.setdefault(n, i)
    grafted = 0
    for si, measure in enumerate(sec_measures):
        for el in measure.findall("direction"):
            if not any(dt.find("rehearsal") is not None
                       for dt in el.findall("direction-type")):
                continue
            bi = base_by_number.get(sec_numbers[si])
            if bi is None:
                continue
            target = base_measures[bi]
            # The base may carry the engine's own copy of this number a
            # bar or two off, where the bar it was read over drifted to;
            # one mark per number, at the bar the number names.
            value = next((dt.find("rehearsal").text for dt in el.findall("direction-type")
                          if dt.find("rehearsal") is not None), None)
            for near in base_measures[max(bi - 3, 0):bi + 4]:
                if near is target:
                    continue
                for d in list(near.findall("direction")):
                    if any(dt.find("rehearsal") is not None
                           and dt.find("rehearsal").text == value
                           for dt in d.findall("direction-type")):
                        near.remove(d)
            if any(dt.find("rehearsal") is not None
                   for d in target.findall("direction")
                   for dt in d.findall("direction-type")):
                continue  # already placed
            target.insert(0, copy.deepcopy(el))
            grafted += 1
    return grafted


def lyric_coverage(measures) -> float:
    """Fraction of measures carrying at least one syllable."""
    if len(measures) == 0:
        return 0.0
    return sum(1 for m in measures
               if m.find(".//lyric") is not None) / len(measures)


def lyric_run(measures) -> int:
    """Longest stretch of consecutive measures carrying a syllable."""
    best = run = 0
    for measure in measures:
        run = run + 1 if measure.find(".//lyric") is not None else 0
        best = max(best, run)
    return best


def graft_lyrics_by_number(base_measures, sec_measures,
                           sec_numbers=None) -> int:
    """Vocal charts route to homr for note quality, but homr never reads
    lyrics. Copy each measure's syllables from the secondary engine onto the
    base measure's notes in order, keyed by printed measure number.

    Only when the secondary engine actually read a lyric line. Page
    furniture - a publisher imprint, a copyright line - lands in Audiveris
    output as <lyric> too, and grafting that typesets the bottom of the
    page into the middle of the score. A sung line runs under most of the
    music; furniture sits on a handful of measures at one page edge, so
    coverage separates them. Neither engine can be trusted to say which
    part is vocal: both label a clarinet part "Voice"."""
    if (lyric_coverage(sec_measures) < LYRIC_COVERAGE_MIN
            or lyric_run(sec_measures) < LYRIC_RUN_MIN):
        return 0
    base_numbers = _printed_numbers(base_measures)
    if sec_numbers is None:
        sec_numbers = _printed_numbers(sec_measures)
    base_by_number = {}
    for i, n in enumerate(base_numbers):
        base_by_number.setdefault(n, i)
    grafted = 0
    for si, measure in enumerate(sec_measures):
        syllables = [note.findall("lyric") for note in measure.findall("note")
                     if note.findall("lyric")]
        if not syllables:
            continue
        bi = base_by_number.get(sec_numbers[si])
        if bi is None:
            continue
        targets = [n for n in base_measures[bi].findall("note")
                   if n.find("rest") is None and n.find("grace") is None
                   and n.find("chord") is None]
        if any(t.find("lyric") is not None for t in targets):
            continue
        for target, lyrics in zip(targets, syllables):
            for lyric in lyrics:
                target.append(copy.deepcopy(lyric))
                grafted += 1
    return grafted


def graft_numbered(base_path: Path, secondary_path: Path,
                   sec_numbers=None) -> int:
    """The printed-number-keyed grafts: rehearsal letters and lyrics. Run
    AFTER multirest-count repair — the numbering these are keyed by depends
    on correct counts."""
    base = ET.parse(base_path)
    base_measures = base.getroot().find("part").findall("measure")
    sec_measures = ET.parse(secondary_path).getroot().find("part").findall(
        "measure")
    if sec_numbers is not None and len(sec_numbers) < len(sec_measures):
        # A numbering shorter than the export (one entry per stack, not
        # mapped onto the measures by `fix_hbars.export_bar_numbers`)
        # cannot number it, and a mark placed by a number that is not its
        # own lands in the wrong bar.
        return 0
    grafted = graft_rehearsals_by_number(base_measures, sec_measures,
                                         sec_numbers)
    grafted += graft_lyrics_by_number(base_measures, sec_measures,
                                      sec_numbers)
    if grafted:
        base.write(base_path, encoding="UTF-8", xml_declaration=True)
    return grafted


# Words worth keeping when Audiveris hands us text. Only single short
# tokens are ever repaired against this, and only by one character: a
# metronome mark, a cue ("W.W./Glockenspiel") or a song title in quotes is
# left exactly as read.
SCORE_TERMS = (
    "rit.", "rall.", "accel.", "cresc.", "decresc.", "dim.", "a tempo", "Fine",
    "Coda", "To Coda", "al Coda", "D.S.", "D.C.", "tutti", "solo", "Soli",
    "dolce", "legato", "stacc.", "simile", "sim.", "Attacca", "poco", "molto",
    "più", "meno", "mosso", "Allegro", "Allegretto", "Andante", "Adagio",
    "Moderato", "Largo", "Lento", "Presto", "Vivace", "Maestoso", "Grave",
    "espress.", "marcato", "ten.", "sfz", "subito", "sempre", "Tempo I",
    "Swing", "Latin", "Rock", "Ballad")

# Systematic OCR confusions seen on the bench: the "ri" ligature reads as
# "n", and a double l as two capital I's.
OCR_CONFUSIONS = {"nt.": "rit.", "raII.": "rall.", "raIl.": "rall.",
                  "pidff": "più f", "piuf": "più f", "Menu": "Meno",
                  "menacmg": "menacing", "Stra1ght": "Straight", "Swmg": "Swing",
                  "Sali": "Soli", "fsub.": "f sub.", "psub.": "p sub.",
                  "pSl/lb.": "p sub.", "Ac eler": "Accel.", "eler": "Accel."}


def _one_edit_apart(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def clean_word(text: str) -> str | None:
    """What a <words> reading should say, or None when it is OCR debris.

    Audiveris emits everything its OCR saw as a direction, and on a scan
    that includes hairpins read as ":-:=-", slash patterns as "+°+o", and
    a torn "rit." as "nt.". Debris is recognised by shape - mostly
    symbols, no letters, one repeated letter, a lone character - and a
    short single token one slip away from a standard term is repaired to
    it. Everything else is kept as read; the bench corpus showed a
    vocabulary whitelist would throw away cue text and titles.
    """
    t = (text or "").strip()
    if not t:
        return None
    letters = sum(c.isalpha() for c in t)
    digits = sum(c.isdigit() for c in t)
    symbols = sum(1 for c in t
                  if not c.isalnum() and not c.isspace()
                  and c not in ".,'\u2019\"\u201c\u201d()-/:=")
    if letters + digits == 0 or symbols / len(t) > 0.3:
        return None
    if len(t) == 1 and not t.isdigit():
        return None
    if letters >= 3 and len(set(t.lower())) == 1:
        return None
    if " " in t or digits or len(t) > 6:
        return t
    if t in OCR_CONFUSIONS:
        return OCR_CONFUSIONS[t]
    lowered = t.lower()
    for term in SCORE_TERMS:
        if lowered == term.lower():
            return t
    for term in SCORE_TERMS:
        if _one_edit_apart(lowered, term.lower()):
            return term
    vowels = set("aeiouy")
    if letters >= 2 and "." not in t and not (set(lowered) & vowels):
        return None
    return t


def clean_words(result_path: Path) -> tuple[int, int]:
    """Apply clean_word to every <words> in the file. Returns (repaired,
    dropped). A direction left with no direction-type is removed."""
    tree = ET.parse(result_path)
    repaired = dropped = 0
    for measure in tree.getroot().iter("measure"):
        for direction in list(measure.findall("direction")):
            for dtype in list(direction.findall("direction-type")):
                for words in list(dtype.findall("words")):
                    cleaned = clean_word(words.text)
                    if cleaned is None:
                        dtype.remove(words)
                        dropped += 1
                    elif cleaned != (words.text or "").strip():
                        words.text = cleaned
                        repaired += 1
                if len(dtype) == 0:
                    direction.remove(dtype)
            if direction.find("direction-type") is None:
                measure.remove(direction)
    if repaired or dropped:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return repaired, dropped


def graft_missing_measures(base_path: Path, secondary_path: Path) -> int:
    """Put back a bar the base engine skipped, from the secondary's read.

    homr can drop a printed bar outright - a single sparse bar of a note
    and rests between two busy ones - and every bar after it then sits
    one early. The two readings are aligned on their note-bearing bars
    only: rest bars carry an empty signature, match any other rest bar,
    and pull the alignment apart around a multirest one engine never
    wrote. A secondary bar that aligns to nothing, with aligned bars on
    both sides, is on the page and missing here. It goes right after the
    base bar its predecessor aligned to - and past the base's rest bars
    there when the secondary itself shows a rest between predecessor and
    missing bar, since that is the printed order. Only short runs are
    trusted: a long unaligned stretch is the two engines disagreeing,
    not one of them skipping. Returns measures inserted."""
    base = ET.parse(base_path)
    part = base.getroot().find("part")
    base_measures = part.findall("measure")
    sec_measures = ET.parse(secondary_path).getroot().find("part").findall("measure")

    def rest_only(measure) -> bool:
        notes = measure.findall("note")
        return bool(notes) and all(n.find("rest") is not None for n in notes)

    base_idx = [i for i, m in enumerate(base_measures) if not rest_only(m)]
    sec_idx = [j for j, m in enumerate(sec_measures) if not rest_only(m)]
    ops = _best_alignment([base_measures[i] for i in base_idx],
                          [sec_measures[j] for j in sec_idx]).get_opcodes()
    aligned_op = lambda op: op[0] == "equal" or (op[0] == "replace" and op[2] - op[1] == op[4] - op[3])

    placements = []  # (base position to insert at, secondary index)
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag != "insert" or j2 - j1 > 2:
            continue
        if not (k > 0 and aligned_op(ops[k - 1]) and k + 1 < len(ops) and aligned_op(ops[k + 1])):
            continue
        # The predecessor is the last bar of the aligned run before the
        # gap, and it aligned one-to-one with the base bar before i1.
        pred_base, pred_sec = base_idx[i1 - 1], sec_idx[j1 - 1]
        for jj in range(j1, j2):
            j = sec_idx[jj]
            position = pred_base + 1
            if any(rest_only(sec_measures[s]) for s in range(pred_sec + 1, j)):
                while position < len(base_measures) and rest_only(base_measures[position]):
                    position += 1
            placements.append((position, j))

    inserted = 0
    for position, j in sorted(placements, reverse=True):
        index = (list(part).index(base_measures[position])
                 if position < len(base_measures) else len(list(part)))
        copy_ = copy.deepcopy(sec_measures[j])
        # The bar's notes are the reading; its attributes belong to the
        # secondary engine's own header and are not carried.
        for attrs in copy_.findall("attributes"):
            copy_.remove(attrs)
        part.insert(index, copy_)
        inserted += 1

    if inserted:
        for number, m in enumerate(part.findall("measure"), start=1):
            m.set("number", str(number))
        base.write(base_path, encoding="UTF-8", xml_declaration=True)
    return inserted


def graft_time_symbol(base_path: Path, secondary_path: Path) -> int:
    """Copy the C / cut-C time symbol from the secondary engine.

    homr always writes a numeric time signature; Audiveris reads whether
    the page printed 4/4 or C, 2/2 or cut time. Only the symbol travels,
    and only onto a signature whose beats already agree, so no duration
    changes. Returns the number of <time> elements stamped."""
    secondary = ET.parse(secondary_path).getroot()
    symbols = {}
    for time in secondary.iter("time"):
        symbol = time.get("symbol")
        if symbol in PAGE_TIME_SYMBOLS:
            symbols.setdefault(
                (time.findtext("beats"), time.findtext("beat-type")), symbol)
    if not symbols:
        return 0

    base = ET.parse(base_path)
    stamped = 0
    for time in base.getroot().iter("time"):
        if time.get("symbol"):
            continue
        symbol = symbols.get(
            (time.findtext("beats"), time.findtext("beat-type")))
        if symbol:
            time.set("symbol", symbol)
            stamped += 1
    if stamped:
        base.write(base_path, encoding="UTF-8", xml_declaration=True)
    return stamped


def _spelling_agnostic(signature: tuple) -> tuple:
    """A signature compared on step and octave, with the accidental dropped."""
    return tuple((step, octave) for step, _, octave in signature)


def _octave_agnostic(signature: tuple) -> tuple:
    """A signature compared on step alone. One engine reading a passage
    an octave off the other - a clef or an 8va misread - is a known
    failure, and it takes every bar of the passage out of alignment."""
    return tuple(step for step, _, _ in signature)


def _best_alignment(base_measures, sec_measures) -> SequenceMatcher:
    """Align the two readings on whichever spelling agrees better.

    The engines disagree about accidentals in a way that is not a musical
    disagreement: homr writes <alter>1</alter> on every F of a G-major part
    while Audiveris leaves the sharp to the key signature, so in a sharp key
    every F fails to match and the alignment collapses. Resolving against the
    key signature does not rescue it either - both engines flip the printed
    key mid-piece (homr claimed four flats on a chart in G).

    So try both spellings and keep whichever aligns more measures. Dropping
    the accidental everywhere is not the answer on its own: it costs
    information, and on a score where the engines DO agree about accidentals
    the looser signature finds spurious matches and picks a worse alignment
    (one vocal part measured 78% strict against 41% loose).
    """
    strict = ([measure_signature(m) for m in base_measures],
              [measure_signature(m) for m in sec_measures])
    loose = ([_spelling_agnostic(s) for s in strict[0]],
             [_spelling_agnostic(s) for s in strict[1]])
    steps = ([_octave_agnostic(s) for s in strict[0]],
             [_octave_agnostic(s) for s in strict[1]])

    best = None
    for base_sigs, sec_sigs in (strict, loose, steps):
        matcher = SequenceMatcher(None, base_sigs, sec_sigs, autojunk=False)
        score = sum(i2 - i1 for op, i1, i2, j1, j2 in matcher.get_opcodes()
                    if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1))
        if best is None or score > best[0]:
            best = (score, matcher)
    return best[1]


def graft_features(base_path: Path, secondary_path: Path) -> tuple[int, int]:
    """Graft directions and repeat/ending barlines from the secondary engine
    into the base file in place. Measures align by pitch signature; equal
    blocks and same-length replace runs map 1:1. Returns (aligned, grafted)."""
    base = ET.parse(base_path)
    base_measures = base.getroot().find("part").findall("measure")
    sec_measures = ET.parse(secondary_path).getroot().find("part").findall(
        "measure")

    matcher = _best_alignment(base_measures, sec_measures)
    aligned = grafted = 0
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if not (op == "equal" or (op == "replace" and i2 - i1 == j2 - j1)):
            continue
        for bi, ai in zip(range(i1, i2), range(j1, j2)):
            aligned += 1
            insert_at = 0
            for el in sec_measures[ai]:
                if el.tag != "direction":
                    continue
                if any(dt.find("rehearsal") is not None
                       for dt in el.findall("direction-type")):
                    continue  # placed by printed number below
                if any(dt.find(tag) is not None
                       for dt in el.findall("direction-type")
                       for tag in FUSION_DIRECTION_TAGS):
                    base_measures[bi].insert(insert_at, copy.deepcopy(el))
                    insert_at += 1
                    grafted += 1
            grafted += graft_barlines(base_measures, bi, sec_measures[ai])
    if grafted:
        base.write(base_path, encoding="UTF-8", xml_declaration=True)
    return aligned, grafted


def app_compat(result_path: Path) -> int:
    """Match the encoding the SyncSheets app digests best. A multi-bar
    rest stays EXPANDED (N real rest measures, done earlier in the
    pipeline) with its <multiple-rest> count on the first: the app counts
    each measure as a bar and reads the marker as a display hint, and a
    notation program draws the one long rest the page prints. (The marker
    was stripped while the app drew with OSMD, which miscounted it.)
    Returns elements removed."""
    tree = ET.parse(result_path)
    removed = 0
    removed += _drop_renderer_traps(tree)
    removed += drop_stray_lyrics(tree)
    removed += tidy_credits(tree)
    if removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return removed


def _credit_key(text: str) -> str:
    """Letters and digits only, ligatures folded, for matching one
    reading of a line against another."""
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower()
                   if c.isalnum())


_CREDIT_NEVER = re.compile(
    r"copyright|©|\(c\)|all rights|reserved|permission|\bbmi\b|ascap|\bllc\b|\binc\b",
    re.IGNORECASE)


def _credit_junk(text: str) -> bool:
    """OCR debris rather than a title line: two scripts in one line, a
    line mostly symbols, one without real words (a stray "rit." or
    "t Bb"), or the copyright notice."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 3 or _CREDIT_NEVER.search(text):
        return True
    words = [t for t in re.split(r"[\s,;:]+", text) if sum(c.isalpha() for c in t) >= 3]
    if len(letters) < 8 and len(words) < 2:
        return True
    hebrew = any("\u0590" <= c <= "\u05ff" for c in letters)
    latin = any(c.isascii() for c in letters)
    if hebrew and latin:
        return True
    symbols = sum(1 for c in text if not c.isalnum() and not c.isspace()
                  and c not in ".,'\u2019\"\u201c\u201d()-/:=&")
    return symbols / max(len(text), 1) > 0.25


def tidy_credits(tree) -> int:
    """One title block, not a page's worth of stray text. The engine
    writes every text it could not classify as a credit: the part name
    on every page, multirest counts, OCR debris, and the same title
    line as fix_titles then positions - sometimes as a merged subtitle
    whose parts repeat other credits. Page headers go (credits on later
    pages, and page-1 text that repeats on them), so do junk, part
    names and their misreadings, and duplicates keep the positioned
    copy. A line fix_titles typed (title, arranger, rights, part label)
    is the page's own and stays. Returns credits removed."""
    root = tree.getroot()
    credits = root.findall("credit")
    if not credits:
        return 0

    def text_of(credit) -> str:
        return " ".join(" ".join(w.text or "" for w in credit.findall("credit-words")).split())

    def set_text(credit, text) -> None:
        words = credit.findall("credit-words")
        words[0].text = text
        for extra in words[1:]:
            credit.remove(extra)

    later_pages = {_credit_key(text_of(c)) for c in credits if (c.get("page") or "1") != "1"}
    part_names = {_credit_key(n.text or "") for n in root.iter("part-name")}
    part_names.discard("")
    title_key = _credit_key(root.findtext("work/work-title") or "")

    def is_part_name(k: str) -> bool:
        return any(pn and (pn in k or k in pn or _one_edit_apart(k, pn))
                   for pn in part_names)

    def skeleton(text: str) -> str:
        return re.sub(r"[^\W\d_]+", "w", text)

    kept = []  # (credit, key, positioned, text)
    removed = 0

    def duplicate_of(k, text):
        for i, (c, ck, pos, t) in enumerate(kept):
            same = (ck == k or (len(min(k, ck, key=len)) >= 8 and (k in ck or ck in k))
                    or skeleton(t) == skeleton(text))
            if same:
                return i
        return None

    for credit in credits:
        text = text_of(credit)
        positioned = any(w.get("justify") for w in credit.findall("credit-words"))
        if (credit.get("page") or "1") != "1":
            root.remove(credit)
            removed += 1
            continue
        # A merged subtitle: keep only the parts that are not junk,
        # part names or lines already present.
        if " \u2014 " in text:
            parts = [p.strip() for p in text.split(" \u2014 ")]
            parts = [p for p in parts if not _credit_junk(p) and not is_part_name(_credit_key(p))
                     and duplicate_of(_credit_key(p), p) is None
                     and _credit_key(p) not in later_pages]
            text = " \u2014 ".join(parts)
            if parts:
                set_text(credit, text)
        k = _credit_key(text)
        # A typed line fix_titles placed was read by a vote of many reads
        # and classified (title, arranger, rights, the part label...): it
        # is the page's own text, not junk, and the renderer draws it by
        # its type, so it neither doubles the work title nor the part name.
        ours = positioned and credit.findtext("credit-type") is not None
        # The title fix_titles places (centred, title size) was read by a
        # vote of several reads: a short one ("Mein!") is no junk.
        voted_title = any(w.get("justify") == "center" and w.get("font-size") == "22"
                          for w in credit.findall("credit-words"))
        # The work title is drawn from <work-title>; a credit that only
        # repeats it (the same line in capitals) would show twice.
        if not text or (not ours and ((_credit_junk(text) and not voted_title)
                                       or is_part_name(k) or (title_key and k == title_key))) \
                or k in later_pages:
            root.remove(credit)
            removed += 1
            continue
        i = duplicate_of(k, text)
        if i is not None and ours and kept[i][2] and kept[i][0].findtext("credit-type"):
            i = None  # two typed lines of the page are two lines
        if i is None:
            kept.append((credit, k, positioned, text))
            continue
        other, ok, opos, otext = kept[i]
        # Between two readings of one line, keep the one that names the
        # work, else the positioned one, else the first.
        prefer_new = ((title_key and title_key in k and title_key not in ok)
                      or (positioned and not opos and not (title_key and title_key in ok)))
        if prefer_new:
            root.remove(other)
            kept[i] = (credit, k, positioned, text)
        else:
            root.remove(credit)
        removed += 1
    # The renderer draws the identification creators in the title block
    # too: a creator that is a part name, junk, or the same line as a
    # kept credit would show twice.
    identification = root.find("identification")
    if identification is not None:
        kept_keys = {k for _, k, _, _ in kept}
        # A creator fix_titles wrote names the person in one of its typed
        # lines ("Rafi Krauz" in "Arr. - Rafi Krauz"): the renderer draws
        # the credit, the creator stays for programs that read creators.
        typed = [(c.findtext("credit-type"), k) for c, k, pos, _ in kept
                 if pos and c.findtext("credit-type")]
        for creator in list(identification.findall("creator")):
            k = _credit_key(creator.text or "")
            if k and any(t == creator.get("type") and k in tk for t, tk in typed):
                continue
            if (not k or _credit_junk(creator.text or "") or is_part_name(k)
                    or k in kept_keys or k in later_pages):
                identification.remove(creator)
                removed += 1
    return removed


def drop_stray_lyrics(tree) -> int:
    """Syllables on an instrumental part are the page's credit block,
    read as lyrics by the engine and hung under whatever notes lay
    nearest. A sung part carries syllables on most of its bars in long
    runs (the graft's own thresholds); a part below them keeps none.
    Returns syllables removed."""
    removed = 0
    for part in tree.getroot().findall("part"):
        measures = part.findall("measure")
        if (lyric_coverage(measures) >= LYRIC_COVERAGE_MIN
                and lyric_run(measures) >= LYRIC_RUN_MIN):
            continue
        for measure in measures:
            for note in measure.findall("note"):
                for lyric in note.findall("lyric"):
                    note.remove(lyric)
                    removed += 1
    return removed


def _drop_renderer_traps(tree) -> int:
    """What OSMD refuses to draw and throws on instead of skipping: an
    octave shift that never closes (the engine saw the "8va" and not
    its end), and a beam on a note printed as a quarter or longer (a
    quarter-note triplet's beam). Returns elements removed."""
    removed = 0
    for part in tree.getroot().findall("part"):
        measures = part.findall("measure")
        # The opening declaration belongs to the first bar. A bar of
        # silence put in before the engine's first bar sits ahead of the
        # divisions and time signature, and its rest is then read with
        # the defaults - four whole notes long.
        first_declared = next((m for m in measures
                               if m.find("attributes/divisions") is not None), None)
        if first_declared is not None and first_declared is not measures[0]:
            attrs = first_declared.find("attributes")
            first_declared.remove(attrs)
            measures[0].insert(0, attrs)
            removed += 1
        # Octave shifts: every start needs a later stop of its number.
        shifts = []  # (measure, direction, shift element)
        for measure in measures:
            for direction in measure.findall("direction"):
                for dtype in direction.findall("direction-type"):
                    for shift in dtype.findall("octave-shift"):
                        shifts.append((measure, direction, dtype, shift))
        open_by_number = {}
        keep = set()
        for entry in shifts:
            shift = entry[3]
            # a bracket on the other staff is another bracket, whatever
            # number the engine gave it
            number = (shift.get("number") or "1", (entry[1].findtext("staff") or "1").strip())
            if shift.get("type") in ("up", "down"):
                open_by_number[number] = entry
            elif shift.get("type") == "stop" and number in open_by_number:
                keep.add(id(open_by_number.pop(number)[3]))
                keep.add(id(shift))
        for measure, direction, dtype, shift in shifts:
            if id(shift) in keep:
                # MuseScore pairs a start with the next stop of its number
                # on any staff: the engine numbers a bracket on the lower
                # staff 1 as well, and the two then take each other's ends
                shift.set("number", (direction.findtext("staff") or "1").strip())
                continue
            dtype.remove(shift)
            if len(dtype) == 0:
                direction.remove(dtype)
            if direction.find("direction-type") is None:
                measure.remove(direction)
            removed += 1
        # Slurs: an end with no beginning, and a beginning with no end.
        # The engine saw half of a slur broken by a line end. Verovio,
        # which draws the score in the app, holds on to a loose end and
        # ties it to the next beginning of its number, however far: one
        # loose end drew a slur over twenty bars of Danzon.
        open_slurs: dict[str, tuple] = {}
        loose = []
        for measure in measures:
            for note in measure.findall("note"):
                found = [(notations, slur) for notations in note.findall("notations")
                         for slur in notations.findall("slur")]
                # a note that ends one slur and begins the next: end first
                found.sort(key=lambda f: f[1].get("type") != "stop")
                for notations, slur in found:
                    number = slur.get("number") or "1"
                    if slur.get("type") == "start":
                        if number in open_slurs:
                            loose.append(open_slurs[number])
                        open_slurs[number] = (note, notations, slur)
                    elif slur.get("type") == "stop":
                        if number in open_slurs:
                            del open_slurs[number]
                        else:
                            loose.append((note, notations, slur))
        loose.extend(open_slurs.values())
        for note, notations, slur in loose:
            notations.remove(slur)
            if len(notations) == 0:
                note.remove(notations)
            removed += 1
        # The same tie written twice on one note (the engine's tie and a
        # slur read as a tie): Verovio joins the second to the note itself.
        for measure in measures:
            for note in measure.findall("note"):
                for holder, tag in [(note, "tie")] + [(n, "tied") for n in note.findall("notations")]:
                    seen = set()
                    for tie in holder.findall(tag):
                        if tie.get("type") in seen:
                            holder.remove(tie)
                            removed += 1
                        seen.add(tie.get("type"))
        # Half of a two-note tremolo: a start with no stop on the next
        # note of its voice, or a stop with no start before it. Verovio
        # builds a two-note figure from each and then refuses to draw
        # it, notes and all. The mark goes, the note stays.
        for measure in measures:
            waiting: dict[str, tuple] = {}
            loose_marks = []
            for note in measure.findall("note"):
                if note.find("chord") is not None:
                    continue
                voice = (note.findtext("voice") or "1").strip()
                marks = [(orn, t) for nt in note.findall("notations")
                         for orn in nt.findall("ornaments") for t in orn.findall("tremolo")
                         if t.get("type") in ("start", "stop")]
                kinds = {t.get("type") for _, t in marks}
                before = waiting.pop(voice, None)
                if "stop" in kinds and before is None:
                    loose_marks += [m for m in marks if m[1].get("type") == "stop"]
                elif "stop" not in kinds and before is not None:
                    loose_marks += before
                if "start" in kinds:
                    waiting[voice] = [m for m in marks if m[1].get("type") == "start"]
            for pending in waiting.values():
                loose_marks += pending
            for ornaments, tremolo in loose_marks:
                ornaments.remove(tremolo)
                removed += 1
            for note in measure.findall("note"):
                for notations in list(note.findall("notations")):
                    for ornaments in list(notations.findall("ornaments")):
                        if len(ornaments) == 0:
                            notations.remove(ornaments)
                    if len(notations) == 0:
                        note.remove(notations)
        # A note written as a chord member of a rest. A drum line in two
        # voices prints a rest of one voice over a note of the other, and
        # the engine stacks them as one chord. That is no chord: Verovio,
        # which draws the score in the app, crashes on it. The note is
        # what sounds, so it takes the rest's place and its length.
        for measure in measures:
            head = None
            for el in list(measure):
                if el.tag in ("backup", "forward"):
                    head = None
                if el.tag != "note":
                    continue
                chord = el.find("chord")
                if chord is None:
                    head = el
                    continue
                if head is None or head.find("rest") is None:
                    continue
                el.remove(chord)
                if el.findtext("duration") != head.findtext("duration"):
                    for tag in ("duration", "type"):
                        ours, theirs = el.find(tag), head.find(tag)
                        if ours is not None and theirs is not None:
                            ours.text = theirs.text
                    for dot in el.findall("dot"):
                        el.remove(dot)
                measure.remove(head)
                head = el
                removed += 1
        # Beams belong to eighths and shorter.
        for measure in measures:
            for note in measure.findall("note"):
                if note.findtext("type") in ("quarter", "half", "whole", "breve", "long"):
                    for beam in note.findall("beam"):
                        note.remove(beam)
                        removed += 1
        # A whole-bar rest is the bar's length by definition. One that
        # was copied from an overfull or odd bar carries a length like
        # nine eighths in 4/4, which the renderer cannot name.
        divisions, beats, beat_type = 1, 4, 4
        for measure in measures:
            for attrs in measure.findall("attributes"):
                divisions = int(attrs.findtext("divisions") or divisions)
                time = attrs.find("time")
                if time is not None:
                    beats = int(time.findtext("beats") or beats)
                    beat_type = int(time.findtext("beat-type") or beat_type)
            bar = max(1, round(divisions * beats * 4 / beat_type))
            for note in measure.findall("note"):
                rest = note.find("rest")
                duration = note.find("duration")
                if rest is None or rest.get("measure") != "yes" or duration is None:
                    continue
                if (duration.text or "").strip() != str(bar):
                    duration.text = str(bar)
                    removed += 1
                # The renderer names a whole-bar rest by its length too,
                # and a bar of 9/8 or 5/8 has no single note value: such
                # a rest is written as the rests that add up to it.
                pieces = _rest_pieces(Fraction(beats * 4, beat_type))
                if len(pieces) > 1:
                    at = list(measure).index(note)
                    measure.remove(note)
                    for k, (quarters, note_type, dots) in enumerate(pieces):
                        piece = ET.Element("note")
                        ET.SubElement(piece, "rest")
                        ET.SubElement(piece, "duration").text = str(
                            max(1, round(quarters * divisions)))
                        ET.SubElement(piece, "type").text = note_type
                        for _ in range(dots):
                            ET.SubElement(piece, "dot")
                        measure.insert(at + k, piece)
                    removed += 1
                # And it is no part of a tuplet, whatever the engine
                # attached to it.
                for tm in note.findall("time-modification"):
                    note.remove(tm)
                    removed += 1
                for notations in note.findall("notations"):
                    for tuplet in notations.findall("tuplet"):
                        notations.remove(tuplet)
                        removed += 1
                    if len(notations) == 0:
                        note.remove(notations)
            removed += _close_tuplets(measure)
    return removed


_REST_VALUES = [  # quarters, type, dots - largest first
    (Fraction(6), "whole", 1), (Fraction(4), "whole", 0), (Fraction(3), "half", 1),
    (Fraction(2), "half", 0), (Fraction(3, 2), "quarter", 1), (Fraction(1), "quarter", 0),
    (Fraction(3, 4), "eighth", 1), (Fraction(1, 2), "eighth", 0),
    (Fraction(3, 8), "16th", 1), (Fraction(1, 4), "16th", 0), (Fraction(1, 8), "32nd", 0)]


def _rest_pieces(quarters: Fraction) -> list[tuple[Fraction, str, int]]:
    """A bar's worth of silence as nameable rests: one when the bar is
    itself a note value, else the fewest that add up to it."""
    for value in _REST_VALUES:
        if value[0] == quarters:
            return [value]
    pieces, left = [], quarters
    for value in _REST_VALUES:
        while left >= value[0]:
            pieces.append(value)
            left -= value[0]
    return pieces or [_REST_VALUES[1]]


def _close_tuplets(measure) -> int:
    """Tuplet brackets made consistent with the time-modifications: the
    engines leave a start without its stop, a stop on a rest that has
    since gone, or a triplet note with no bracket at all, and the
    renderer then names the note by its real length (a third of a
    quarter) and has no name for it. Every existing bracket on the
    measure goes; consecutive notes of one ratio are bracketed
    `actual-notes` at a time. Returns notations changed."""
    changed = 0
    notes = [n for n in measure.findall("note")
             if n.find("grace") is None and n.find("chord") is None]
    for note in measure.findall("note"):
        for notations in note.findall("notations"):
            for tuplet in notations.findall("tuplet"):
                notations.remove(tuplet)
                changed += 1
            if len(notations) == 0:
                note.remove(notations)

    def bracket(group):
        nonlocal changed
        for note, kind in ((group[0], "start"), (group[-1], "stop")):
            notations = note.find("notations")
            if notations is None:
                notations = ET.SubElement(note, "notations")
            ET.SubElement(notations, "tuplet", type=kind)
            changed += 1

    run, ratio = [], None
    for note in notes:
        tm = note.find("time-modification")
        this = (tm.findtext("actual-notes"), tm.findtext("normal-notes")) if tm is not None else None
        if this != ratio and run:
            bracket(run)
            run = []
        ratio = this
        if this is None:
            continue
        run.append(note)
        if len(run) == int(this[0] or 0):
            bracket(run)
            run = []
    if run:
        bracket(run)
    return changed

