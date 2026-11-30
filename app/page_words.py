"""Text over the staff that is not words, read from the page ink.

Audiveris hands every piece of text it sees to the score as words, and
some of that text is notation the score holds in another form, or the
ink of something else read as letters:

- a metronome mark is a note glyph, an equals sign and a number
  ("quarter = 110"). Audiveris reads the glyph as a letter ("J-82",
  "-J.110"), so the mark is found here by its shape: a note head with
  a stem, then "=" and two or three figures;
- a boxed number is the bar number set in a frame (rehearsal anchor),
  never words: the frame is found by its four sides;
- the small number at a system's start is the bar number, whatever
  letters the OCR made of it ("so" for 90): it re-reads as the number
  of the bar it stands over;
- a chord name read as words beside one of those ("Ab" next to a
  boxed 101) is the chord-name reader's (`lead_chords`), not words;
- a road-map "Fine" read off the ink of a chord name ("F#o7" read as
  "Fie") is that chord name.

Words that stay are read again from their own ink when Audiveris's
reading is no term and the re-read is one ("Elf. ." for "rit. . . .").
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

# A note glyph of a metronome mark, in interlines: its whole height
# (head and stem) and its width (the head).
NOTE_H_IL = (2.0, 4.6)
NOTE_W_IL = (0.7, 2.0)
# How far right of the glyph the "=" and the figures may run.
MARK_SPAN_IL = 7.0
# How far above the top staff line a metronome mark may stand.
MARK_ABOVE_IL = 7.0
BPM_RANGE = (30, 260)
# How far above the top staff line a boxed bar number may stand: over a
# row of chord names it stands higher than a metronome mark.
BOX_ABOVE_IL = 10.0


def _components(region: np.ndarray):
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8),
                                                           connectivity=8)
    return labels, [(i, *(int(v) for v in stats[i])) for i in range(1, n)]


def _note_glyph(mask: np.ndarray, il: float) -> str | None:
    """'quarter' or 'half' when one piece of ink is a note with a stem
    going up from its head: a head (an oval about an interline across)
    at the foot, a thin stem above it on the head's right. A filled head
    is a quarter, an open one a half. None for anything else."""
    h, w = mask.shape
    if not (NOTE_H_IL[0] * il <= h <= NOTE_H_IL[1] * il
            and NOTE_W_IL[0] * il <= w <= NOTE_W_IL[1] * il):
        return None
    head_h = max(int(0.4 * h), 2)
    upper = mask[:h - head_h]
    # the stem: every row of the upper part is a narrow run of ink, and
    # the runs stand in one column
    widths = upper.sum(axis=1)
    if (widths == 0).any() or widths.max() > max(0.4 * il, 0.35 * w + 1):
        return None
    cols = [np.nonzero(r)[0].mean() for r in upper]
    if np.ptp(cols) > 0.35 * il or np.mean(cols) < 0.4 * w:
        return None
    foot = mask[h - head_h:]
    if foot.any(axis=0).sum() < 0.8 * w or foot.any(axis=0).sum() < 0.7 * il:
        return None
    # open head: paper enclosed by the foot's ink
    import cv2

    padded = np.pad((~foot).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(padded, None, (0, 0), 0)
    hole = padded[1:-1, 1:-1].sum()
    return "half" if hole > 0.04 * foot.size else "quarter"


def _holes(mask: np.ndarray) -> list[float]:
    """The enclosed paper of one glyph: each hole's centre height as a
    share of the glyph's height (0 top, 1 foot); specks are not holes."""
    import cv2

    padded = np.pad((~mask).astype(np.uint8), 1, constant_values=1)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(padded, connectivity=4)
    outside = labels[0, 0]
    return [float((centres[i][1] - 1) / mask.shape[0]) for i in range(1, n)
            if i != outside and stats[i][4] >= 4]


def _digit_text(mask: np.ndarray) -> str:
    """What one figure (or two run together) says. Handwritten figures
    defeat tesseract on their loops (a 6 read as 26, an 8 as 3), so the
    loops decide: two holes are an 8, one low hole a 6, one high hole a
    9, one in the middle a 0 (or a closed 4, as tesseract says). A
    figure with no hole is tesseract's, among the figures that have
    none. "" when it cannot be read."""
    from PIL import Image

    from app.chord_names import ocr

    h, w = mask.shape
    canvas = np.full((h + 40, w + 40), 255, np.uint8)
    canvas[20:20 + h, 20:20 + w][mask] = 0
    image = Image.fromarray(canvas)
    # two figures touching; one bold figure is up to 0.76 of its height
    wide = w > 0.8 * h
    reads = [ocr(image.resize((int(image.width * k), int(image.height * k)), Image.LANCZOS),
                 not wide, "0123456789") for k in (1, 2)]
    if wide:
        both = [r for r in reads if re.fullmatch(r"\d\d", r)]
        return both[0] if both and len(set(both)) == 1 else ""
    holes = _holes(mask)
    said = {r for r in reads if r}
    if len(holes) >= 2:
        return "8"
    if len(holes) == 1:
        y = holes[0]
        if y > 0.58:
            return "6"
        if y < 0.42:
            return "9"
        return "4" if said == {"4"} else "0"
    plain = {r for r in said if r in "12357" or r == "4"}
    return plain.pop() if len(plain) == 1 and said == plain else ""


def _read_bpm(labels: np.ndarray, comps: list, glyph: tuple, il: float
              ) -> tuple[int, int] | None:
    """The number of a metronome mark and the x its last figure ends at:
    right of the note glyph, an "=" (one or two short level bars) and
    then two or three figures, each close to the one before. None when
    the ink there is not that."""
    _i, gx, gy, gw, gh, _a = glyph
    right = sorted((c for c in comps if c[1] > gx + gw - 1 and c[1] < gx + gw + MARK_SPAN_IL * il
                    and c[2] < gy + gh + il and c[2] + c[4] > gy), key=lambda c: c[1])
    edge, bars, figures = gx + gw, 0, []
    for c in right:
        _ci, x, y, w, h, _a = c
        if x - edge > 1.2 * il:
            break
        flat = h < 0.8 * il and w > 1.2 * h
        if flat and not figures:
            bars += 1
        elif 1.2 * il <= h <= 2.6 * il and bars:
            figures.append(c)
        elif not (h < 0.3 * il and w < 0.3 * il):   # a speck is nothing
            break
        edge = max(edge, x + w)
    if not bars or not figures:
        return None
    text = "".join(_digit_text(labels[c[2]:c[2] + c[4], c[1]:c[1] + c[3]] == c[0])
                   for c in figures)
    if not re.fullmatch(r"\d{2,3}", text) or len(text) != sum(
            2 if c[3] > 1.3 * 0.55 * c[4] else 1 for c in figures):
        return None
    bpm = int(text)
    return (bpm, edge) if BPM_RANGE[0] <= bpm <= BPM_RANGE[1] else None


_SEEN: dict = {}


def _once(fn):
    """A page reader run once per project file (the steps below share
    what they read), keyed by path and modification time."""
    def wrapped(omr_path):
        p = Path(omr_path)
        key = (fn.__name__, str(p), p.stat().st_mtime_ns)
        if key not in _SEEN:
            if len(_SEEN) > 32:
                _SEEN.clear()
            _SEEN[key] = fn(p)
        return list(_SEEN[key])
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


@_once
def detect_metronomes(omr_path: Path) -> list[tuple[int, int, int, tuple]]:
    """(sheet ordinal, x, y, (bpm, unit, dotted, box)) for each metronome
    mark printed over a system: the note glyph's left edge and middle,
    and the mark's box (x0, y0, x1, y1) in page pixels."""
    from PIL import Image

    from app.fix_hbars import _sheet_roots, _staff_at

    found = []
    with zipfile.ZipFile(omr_path) as z:
        for sheet_index, root in _sheet_roots(omr_path):
            name = f"sheet#{sheet_index + 1}"
            page = Image.open(io.BytesIO(z.read(f"{name}/BINARY.png"))).convert("L")
            ink = np.asarray(page) < 128
            for system in root.iter("system"):
                staff = system.find(".//staff")
                lines = staff.findall("lines/line") if staff is not None else []
                stacks = system.findall("stack")
                if len(lines) < 5 or not stacks:
                    continue
                x0 = int(min(float(s.get("left")) for s in stacks))
                x1 = int(max(float(s.get("right")) for s in stacks))
                top, bottom = _staff_at(lines, x0)
                il = (bottom - top) / 4
                ya = max(0, int(top - MARK_ABOVE_IL * il))
                yb = int(top - 0.3 * il)
                if yb - ya < 3 * il:
                    continue
                region = ink[ya:yb, max(0, x0 - int(2 * il)):x1]
                ox = max(0, x0 - int(2 * il))
                labels, comps = _components(region)
                for i, x, y, w, h, _area in comps:
                    unit = _note_glyph(labels[y:y + h, x:x + w] == i, il)
                    if unit is None:
                        continue
                    # a dot right after the head makes it dotted
                    dot = [c for c in comps if c[0] != i and 0 <= c[1] - (x + w) < 0.8 * il
                           and c[3] < 0.6 * il and c[4] < 0.6 * il
                           and y + 0.5 * h <= c[2] <= y + h]
                    glyph = (i, x, y, w, h, _area)
                    if dot:
                        d = dot[0]
                        glyph = (i, x, y, d[1] + d[3] - x, h, _area)
                    read = _read_bpm(labels, comps, glyph, il)
                    if read is None:
                        continue
                    bpm, end = read
                    found.append((sheet_index, ox + x, ya + y + h // 2,
                                  (bpm, unit, bool(dot), (ox + x, ya + y, ox + end, ya + y + h))))
    return found


def place_metronomes(omr_path: Path, result_path: Path, hbars: list[dict],
                     marks: list | None = None) -> int:
    """Each metronome mark on the page as a <metronome> with its <sound
    tempo>, at the start of the bar it stands over. A bar that already
    holds a metronome mark keeps it. Returns marks placed."""
    from app.fix_hbars import _locate_marks, _measure_index_by_number

    marks = detect_metronomes(omr_path) if marks is None else marks
    if not marks:
        return 0
    located = _locate_marks(omr_path, hbars, marks, band="above", containing=True)
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None:
        return 0
    measures = part.findall("measure")
    by_number = _measure_index_by_number(measures)
    placed = 0
    for number, (bpm, unit, dotted, _box) in located:
        bi = by_number.get(number)
        if bi is None or measures[bi].find(".//metronome") is not None:
            continue
        measure = measures[bi]
        # The same printed mark, put one bar off by the reader that knows
        # only where its number stands ("= 172" ends over the next bar):
        # the mark belongs to the bar its note glyph stands over.
        for near in (bi - 1, bi + 1):
            if not 0 <= near < len(measures):
                continue
            for other in measures[near].findall("direction"):
                if other.findtext(".//metronome/per-minute") == str(bpm):
                    measures[near].remove(other)
        d = ET.Element("direction", placement="above")
        metronome = ET.SubElement(ET.SubElement(d, "direction-type"), "metronome")
        ET.SubElement(metronome, "beat-unit").text = unit
        if dotted:
            ET.SubElement(metronome, "beat-unit-dot")
        ET.SubElement(metronome, "per-minute").text = str(bpm)
        quarters = (2 if unit == "half" else 1) * (1.5 if dotted else 1)
        ET.SubElement(d, "sound", tempo=f"{bpm * quarters:g}")
        at = 0
        for k, child in enumerate(measure):
            if child.tag in ("print", "attributes") or (
                    child.tag == "barline" and child.get("location") == "left"):
                at = k + 1
        measure.insert(at, d)
        placed += 1
    if placed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return placed


# ------------------------------------------------------------------ words

def _overlap(a, b, pad: float = 0.0) -> bool:
    return (a[0] - pad < b[2] and b[0] - pad < a[2]
            and a[1] - pad < b[3] and b[1] - pad < a[3])


def _systems(root) -> list[tuple[float, float, float, float]]:
    """(left x, top line y, bottom line y of the first staff, interline)
    of every system of a sheet."""
    from app.fix_hbars import _staff_at

    out = []
    for system in root.iter("system"):
        staff = system.find(".//staff")
        lines = staff.findall("lines/line") if staff is not None else []
        stacks = system.findall("stack")
        if len(lines) < 5 or not stacks:
            continue
        x0 = min(float(st.get("left")) for st in stacks)
        top, bottom = _staff_at(lines, x0)
        out.append((x0, top, bottom, (bottom - top) / 4))
    return out


@_once
def boxed_numbers(omr_path: Path) -> list[tuple]:
    """(sheet ordinal, x, y, number) for each number printed in a frame
    over a system: the bar number set in a box, the score's rehearsal
    anchor. The frame is told by its four sides (`chord_names.Names`),
    the figures inside are read one by one; a box with a figure that
    cannot be read is left out. x is the frame's middle, y its foot."""
    from PIL import Image

    from app.chord_names import Names
    from app.fix_hbars import _sheet_roots

    found = []
    with zipfile.ZipFile(omr_path) as z:
        for sheet_index, root in _sheet_roots(omr_path):
            name = f"sheet#{sheet_index + 1}"
            ink = np.asarray(Image.open(io.BytesIO(z.read(f"{name}/BINARY.png"))).convert("L")) < 128
            for x0, top, _bottom, il in _systems(root):
                ya, yb = max(0, int(top - BOX_ABOVE_IL * il)), int(top - 0.2 * il)
                if yb - ya < 3 * il:
                    continue
                names = Names(ink, max(0, int(x0 - 3 * il)), ink.shape[1], ya, yb, il)
                for b in names.boxes():
                    inside = [p for p in b["inside"] if p["h"] >= 0.8 * il]
                    if not inside:
                        continue
                    # A level bar among the figures is an "=": a metronome
                    # mark set in a frame, its note the "figure" before it.
                    if any(p["w"] >= 0.5 * il and p["h"] <= 0.4 * p["w"]
                           for p in b["inside"]):
                        continue
                    # figure by figure, loops deciding (see _digit_text)
                    text = "".join(_digit_text(names.lab[p["y"]:p["y"] + p["h"],
                                                         p["x"]:p["x"] + p["w"]] == p["i"])
                                   for p in sorted(inside, key=lambda p: p["x"]))
                    if not re.fullmatch(r"\d{1,3}", text):
                        continue
                    f = b["frame"]
                    found.append((sheet_index, int(names.ox + f["x"] + f["w"] / 2),
                                  int(names.oy + f["y"] + f["h"]), text,
                                  (names.ox + f["x"], names.oy + f["y"],
                                   names.ox + f["x"] + f["w"], names.oy + f["y"] + f["h"])))
    return found


def _reread(page, box, il: float) -> str | None:
    """Tesseract's reading of one sentence's own ink, held against the
    score terms: the term at least two of three sizes agree on, or None."""
    from PIL import Image

    from app.fix_titles import _tsv_words
    from app.postprocess import SCORE_TERMS, clean_word

    x0, y0, x1, y1 = (int(v) for v in box)
    pad = int(0.5 * il)
    crop = page.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
    votes = Counter()
    for height in (24, 32, 48):
        k = height / max(1, y1 - y0)
        img = crop.resize((max(1, int(crop.width * k)), max(1, int(crop.height * k))), Image.LANCZOS)
        words = [w for w, _c, _k in _tsv_words(img, "eng", "7")]
        # a run of dots after the word ("rit. . . .") is the word's line
        words = [w for w in words if re.search(r"[A-Za-z]", w)]
        if not words:
            continue
        read = " ".join(words).lower()
        # the full stop of an abbreviation is often read as a comma or lost
        for form in (read, read.rstrip(".,;:") + "."):
            said = clean_word(form)
            if said and said.lower() in {t.lower() for t in SCORE_TERMS}:
                votes[said.lower()] += 1
                break
    if not votes:
        return None
    term, n = votes.most_common(1)[0]
    return next(t for t in SCORE_TERMS if t.lower() == term) if n >= 2 else None


def tidy_words(omr_path: Path, result_path: Path, hbars: list[dict]) -> tuple[int, int]:
    """Words placed from Audiveris's sentences (`fix_hbars.place_text`)
    that are other notation's ink, taken out; words whose reading is no
    term re-read from their ink. Debris is a sentence that overlaps:
    a metronome mark (`place_metronomes` writes it), a boxed number
    (the frame and what OCR made of it, with at most a chord name
    beside it, which `lead_chords` writes), or the bar number printed
    small at a system's start. Returns (dropped, repaired)."""
    from PIL import Image

    from app.chord_names import parse_chord, tidy
    from app.fix_hbars import (_locate_marks, _measure_index_by_number,
                               _sheet_roots, _tidy_text)
    from app.postprocess import SCORE_TERMS, clean_word

    sentences = _sentence_boxes(omr_path)
    if not sentences:
        return 0, 0
    metronomes = detect_metronomes(omr_path)
    boxes = boxed_numbers(omr_path)
    if not _bar_number_boxes(omr_path, hbars, boxes):
        boxes = []
    terms = {t.lower() for t in SCORE_TERMS}
    verdicts = []          # (sheet, x, y, value, new value or None to drop)
    pages = {}
    with zipfile.ZipFile(omr_path) as z:
        for sheet_index, root in _sheet_roots(omr_path):
            systems = _systems(root)
            for sheet, (x, y, w, h), text in sentences:
                if sheet != sheet_index:
                    continue
                value = clean_word(_tidy_text(text))
                if value is None or not any(c.isalpha() for c in value):
                    continue
                box = (x, y, x + w, y + h)
                near = [s for s in systems if s[1] - MARK_ABOVE_IL * s[3] < y + h / 2 < s[2] + 6 * s[3]]
                il = near[0][3] if near else (h / 1.6)
                debris = any(m[0] == sheet and _overlap(box, m[3][3], 0.5 * il) for m in metronomes)
                for b in boxes:
                    if b[0] == sheet and _overlap(box, b[4], 0.2 * il):
                        rest = re.sub(r"[\d\W_]+", " ", text).split()
                        if all(len(t) <= 2 or parse_chord(tidy(t)) for t in rest):
                            debris = True
                for sx0, top, _bottom, sil in near:
                    # the bar number at a system's head: small, over the
                    # first barline, no further right than a figure or three
                    if (abs(x - sx0) < 1.5 * sil and x + w < sx0 + 2.5 * sil
                            and h < 1.6 * sil and y + h < top):
                        debris = True
                if debris:
                    verdicts.append((sheet, x, y + h // 2, value, None))
                    continue
                # only a short reading that is no term is re-read: a
                # longer line ("Allegro (q=124)") carries more than a term
                if value.lower() in terms or re.search(r"[\d=()]", value) \
                        or len(value.split()) > 2:
                    continue
                if sheet not in pages:
                    pages[sheet] = Image.open(io.BytesIO(z.read(
                        f"sheet#{sheet + 1}/BINARY.png"))).convert("L")
                term = _reread(pages[sheet], box, il)
                if term is not None:
                    if term.lower() != value.lower():
                        verdicts.append((sheet, x, y + h // 2, value, term))
                elif len(re.sub(r"\W", "", value)) <= 3 and _joined_to_staff(pages[sheet], box, il):
                    verdicts.append((sheet, x, y + h // 2, value, None))
    if not verdicts:
        return 0, 0
    # located the way place_text located them: over a staff, else under
    marks = [(sh, x, y, k) for k, (sh, x, y, _v, _n) in enumerate(verdicts)]
    located = _locate_marks(omr_path, hbars, marks, band="above")
    seen = {k for _n, k in located}
    located += _locate_marks(omr_path, hbars, [m for m in marks if m[3] not in seen],
                             band="below", containing=True)
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None:
        return 0, 0
    measures = part.findall("measure")
    by_number = _measure_index_by_number(measures)
    dropped = repaired = 0
    for number, k in located:
        _sh, _x, _y, value, new = verdicts[k]
        bi = by_number.get(number)
        if bi is None:
            continue
        for measure in measures[max(bi - 1, 0):bi + 2]:
            hit = _find_words(measure, value)
            if hit is None:
                continue
            direction, dtype, words = hit
            if new is None:
                dtype.remove(words)
                if len(dtype) == 0:
                    direction.remove(dtype)
                if direction.find("direction-type") is None:
                    measure.remove(direction)
                dropped += 1
            else:
                words.text = new
                repaired += 1
            break
    if dropped or repaired:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return dropped, repaired


def _joined_to_staff(page, box, il: float) -> bool:
    """True when the ink of a short word is one piece with ink that runs
    far beyond it (a staff line, a barline): printed text never touches
    the staff, but a sharp of a key signature that Audiveris read as
    letters ("J,") does."""
    import cv2

    x0, y0, x1, y1 = (int(v) for v in box)
    reach = int(6 * il)
    ya, xa = max(0, y0 - reach), max(0, x0 - reach)
    region = (np.asarray(page.crop((xa, ya, x1 + reach, y1 + reach))) < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    inside = labels[y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    ids, counts = np.unique(inside[inside > 0], return_counts=True)
    if not len(ids):
        return False
    main = ids[np.argmax(counts)]
    return bool(stats[main][2] > (x1 - x0) + 4 * il)


def _find_words(measure, value: str):
    for direction in measure.findall("direction"):
        for dtype in direction.findall("direction-type"):
            for words in dtype.findall("words"):
                if " ".join((words.text or "").split()) == " ".join(value.split()):
                    return direction, dtype, words
    return None


def _sentence_boxes(omr_path: Path) -> list[tuple[int, tuple[int, int, int, int], str]]:
    """(sheet ordinal, (x, y, w, h), text) of the sentences
    `fix_hbars._omr_text` offers, with their whole box."""
    from app.fix_hbars import _centre, _omr_text, _sheet_roots, TEXT_ROLES

    offered = {(s, x, y) for s, x, y, _t in _omr_text(omr_path)}
    out = []
    for sheet_index, root in _sheet_roots(omr_path):
        words = []
        for w in root.iter("word"):
            box = _centre(w)
            if box is not None and (w.get("value") or "").strip():
                words.append((box, w.get("value").strip()))
        for sentence in root.iter("sentence"):
            if sentence.get("role") not in TEXT_ROLES:
                continue
            box = _centre(sentence)
            if box is None:
                continue
            x, y, w, h = box
            if (sheet_index, x, y + h // 2) not in offered:
                continue
            inside = sorted((bx, v) for (bx, by, bw, bh), v in words
                            if x - 2 <= bx + bw / 2 <= x + w + 2 and y - 2 <= by + bh / 2 <= y + h + 2)
            out.append((sheet_index, box, " ".join(v for _, v in inside)))
    return out


# ------------------------------------------------------------- road map

def drop_fine_on_chord_names(omr_path: Path, result_path: Path, hbars: list[dict]) -> int:
    """A "Fine" read off ink that the chord-name reader reads as a chord
    name is that chord name ("F#o7" read as "Fie"), not the end of the
    piece: a false Fine changes how the piece is played, so it goes, both
    its words and its <sound fine>. A Fine the chord-name reader does not
    claim is left alone, with or without a jump to it (a minuet's Fine
    before its trio stands even when the D.C. was not read). Returns Fine
    marks removed."""
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None or not any(s.get("fine") for s in part.iter("sound")):
        return 0
    from app import lead_chords, structure_marks as sm

    pages = lead_chords.read_pages(omr_path, False, hbars) or []
    names = {p["sheet"]: [n["box"] for n in p["names"] if n.get("box")] for p in pages}
    if not any(names.values()):
        return 0
    claimed = []                          # (sheet ordinal, x, y, k)
    for sheet in sm._sheets(Path(omr_path)):
        boxes = names.get(f"sheet#{sheet.index + 1}", [])
        if not boxes:
            continue
        signs = sm._signs(sheet)
        for phrase in sm._phrases(sm._ocr(sm._text_page(sheet, signs)), signs, sheet.il):
            if sm._read_phrase(phrase) != "fine":
                continue
            box = (phrase["x0"], phrase["y0"], phrase["x1"], phrase["y1"])
            if any(_overlap(box, b, 0.3 * sheet.il) for b in boxes):
                claimed.append((sheet.index, int(phrase["x0"]), int((phrase["y0"] + phrase["y1"]) / 2),
                                len(claimed)))
    if not claimed:
        return 0
    from app.fix_hbars import _locate_marks, _measure_index_by_number

    measures = part.findall("measure")
    by_number = _measure_index_by_number(measures)
    removed = 0
    for number, _k in _locate_marks(omr_path, hbars, claimed, band="above", containing=True):
        bi = by_number.get(number)
        if bi is None:
            continue
        # the road map writes a Fine at the end of its bar or the next
        for measure in measures[bi:bi + 2]:
            fine = next((d for d in measure.findall("direction")
                         if d.find("sound") is not None and d.find("sound").get("fine")), None)
            if fine is not None:
                measure.remove(fine)
                removed += 1
                break
    if removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return removed


def _bar_number_boxes(omr_path: Path, hbars: list[dict], boxes: list) -> list:
    """(bar number, text) of each box, when most boxes read as their own
    bar's number; else [] (the boxes are something else)."""
    from app.fix_hbars import _locate_marks

    if not boxes:
        return []
    located = _locate_marks(omr_path, hbars, [b[:4] for b in boxes])
    agree = sum(1 for number, text in located if text == str(number))
    if len(located) < 2 or 3 * agree < 2 * len(located):
        return []
    return located


def place_boxed_numbers(omr_path: Path, result_path: Path, hbars: list[dict],
                        boxes: list | None = None) -> int:
    """Boxed bar numbers as rehearsal marks, the way the chart readers
    write them (`partitura`, `drum_grid`): a <rehearsal> at the start of
    the bar the box stands over. When most boxes read as their own bar's
    number the score boxes its bar numbers, and a box that reads
    otherwise ("18" over bar 78, a 7 read as a 1) is a slip of the
    reader and takes its bar's number (`partitura._boxes_as_bar_numbers`).
    When the boxes are not mostly bar numbers nothing is placed. A bar
    that already holds a rehearsal mark keeps it. Returns marks placed."""
    from app.fix_hbars import _locate_marks, _measure_index_by_number

    boxes = boxed_numbers(omr_path) if boxes is None else boxes
    if not boxes:
        return 0
    located = _bar_number_boxes(omr_path, hbars, boxes)
    if not located:
        return 0
    # Only a score that boxes its bar numbers: most boxes read as their
    # own bar's number. Boxed figures that are not bar numbers (cue
    # numbers, boxed letters the figure reader took for digits) are left
    # to the steps that read them.
    located = [(number, str(number)) for number, _t in located]
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None:
        return 0
    measures = part.findall("measure")
    by_number = _measure_index_by_number(measures)
    placed = 0
    for number, text in located:
        bi = by_number.get(number)
        if bi is None or measures[bi].find(".//rehearsal") is not None:
            continue
        d = ET.Element("direction", placement="above")
        ET.SubElement(ET.SubElement(d, "direction-type"), "rehearsal").text = text
        at = 0
        for k, child in enumerate(measures[bi]):
            if child.tag in ("print", "attributes") or (
                    child.tag == "barline" and child.get("location") == "left"):
                at = k + 1
        measures[bi].insert(at, d)
        placed += 1
    if placed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return placed


# ------------------------------------------------- a term with its dashed line

# A tempo or dynamic change that lasts is printed as its word and a line of
# dashes ("rit. - - - -"). Audiveris reads the word together with the
# dashes, and when the dashes win the sentence is all dots and the word is
# gone. The dashes, in interlines: each short and thin, at least
# TERM_DASHES on one line, set wider apart than an 8va bracket's.
TERM_DASH_GAP_IL = (1.0, 4.5)
TERM_DASHES = 4
# the word stands within this of the first dash, on the dashes' line
TERM_REACH_IL = 7.0
# the terms that last, and so take a line; any other word beside dashes is
# beside something else (the beams of a swing figure after "Bright Swing")
LASTING_TERMS = ("rit.", "rall.", "accel.", "cresc.", "decresc.", "dim.")


def _dash_runs(ink: np.ndarray, il: float) -> list[tuple[int, int, float]]:
    """(left x, right x, y) of every line of dashes on a sheet."""
    from app.cross_staff import OTTAVA_DASH_H, OTTAVA_DASH_W

    _labels, comps = _components(ink)
    dashes = sorted((x, y, w, h) for _i, x, y, w, h, area in comps
                    if OTTAVA_DASH_W[0] * il <= w <= OTTAVA_DASH_W[1] * il
                    and h <= OTTAVA_DASH_H * il and area >= 0.6 * w * h)
    runs: list[list] = []
    for d in dashes:
        for run in runs:
            last = run[-1]
            gap = d[0] - (last[0] + last[2])
            if (abs((d[1] + d[3] / 2) - (last[1] + last[3] / 2)) <= 0.25 * il
                    and 0 < gap <= TERM_DASH_GAP_IL[1] * il):
                run.append(d)
                break
        else:
            runs.append([d])
    # every dash joins its nearest neighbour first, so a bracket's close
    # dashes make one close run and never a wide one of every other dash
    return [(run[0][0], run[-1][0] + run[-1][2],
             sum(d[1] + d[3] / 2 for d in run) / len(run))
            for run in runs if len(run) >= TERM_DASHES
            and float(np.median([b[0] - (a[0] + a[2]) for a, b in zip(run, run[1:])]))
            >= TERM_DASH_GAP_IL[0] * il]


@_once
def dashed_terms(omr_path: Path) -> list[tuple[int, int, int, str]]:
    """(sheet ordinal, x, y, term) for each score term printed at the
    head of a line of dashes: the word's left edge, the dashes' height.
    The word is the ink standing left of the first dash, on the dashes'
    line and free of the staff; it is taken only when it reads as a
    score term (`_reread`), or when its ink is that of one in the same
    book that did."""
    from PIL import Image

    from app.fix_hbars import _sheet_roots

    found, read, unread = [], [], []
    with zipfile.ZipFile(omr_path) as z:
        for sheet_index, root in _sheet_roots(omr_path):
            interline = root.find("scale/interline")
            if interline is None:
                continue
            il = float(interline.get("main"))
            page = Image.open(io.BytesIO(z.read(
                f"sheet#{sheet_index + 1}/BINARY.png"))).convert("L")
            ink = np.asarray(page) < 128
            for start, _end, y in _dash_runs(ink, il):
                x0, y0 = max(0, int(start - TERM_REACH_IL * il)), max(0, int(y - 2.5 * il))
                x1, y1 = int(start - 0.2 * il), int(y + 1.0 * il)
                _labels, comps = _components(ink[y0:y1, x0:x1])
                # letters: whole inside the window, on the dashes' line
                letters = [(x0 + x, y0 + cy, w, h) for _i, x, cy, w, h, _a in comps
                           if x > 0 and cy > 0 and cy + h < y1 - y0
                           and 0.5 * il <= h <= 2.2 * il and w <= 2.5 * il
                           and y0 + cy + h >= y - 0.6 * il]
                if len(letters) < 2:
                    continue
                box = (min(c[0] for c in letters), min(c[1] for c in letters),
                       max(c[0] + c[2] for c in letters), max(c[1] + c[3] for c in letters))
                mask = ink[box[1]:box[3], box[0]:box[2]]
                term = _reread(page, box, il)
                if term is None:
                    unread.append((sheet_index, box[0], int(y), mask))
                elif term in LASTING_TERMS:
                    found.append((sheet_index, box[0], int(y), term))
                    read.append((term, mask))
    # the same word in the same hand, where the reader failed: its ink
    # lies on the ink of one that was read (a barline may hide either
    # one's first letter, so the two are laid right edge to right edge)
    for sheet_index, x, y, mask in unread:
        scores = [(_same_ink(mask, known), term) for term, known in read]
        if scores and max(scores)[0] >= SAME_WORD_INK:
            found.append((sheet_index, x, y, max(scores)[1]))
    return sorted(found)


# two inks of one word in one book cover each other this well (0.87 between
# two "rit." of the piano book; 0.3 for unlike words)
SAME_WORD_INK = 0.7


def _same_ink(a: np.ndarray, b: np.ndarray) -> float:
    """How well two word inks cover each other over the width they
    share, right edges together, at the best shift of a few pixels."""
    w = min(a.shape[1], b.shape[1])
    if w < 8 or abs(a.shape[0] - b.shape[0]) > 4:
        return 0.0
    a, b = a[:, a.shape[1] - w:], b[:, b.shape[1] - w:]
    h = max(a.shape[0], b.shape[0]) + 4
    best = 0.0
    for dy in range(5):
        for dx in range(-2, 3):
            one, two = np.zeros((h, w + 4), bool), np.zeros((h, w + 4), bool)
            one[2:2 + a.shape[0], 2:2 + w] = a
            if dy + b.shape[0] > h:
                continue
            two[dy:dy + b.shape[0], 2 + dx:2 + dx + w] = b
            best = max(best, float((one & two).sum()) / max(1, int((one | two).sum())))
    return best


def place_dashed_terms(omr_path: Path, result_path: Path, hbars: list[dict]) -> int:
    """Write each term that heads a line of dashes over the bar it starts
    in, unless that bar or a neighbour already says it (`place_text` kept
    the sentence when Audiveris read the word). Returns terms placed."""
    from app.fix_hbars import _locate_marks, _measure_index_by_number, _sheet_roots

    terms = dashed_terms(omr_path)
    if not terms:
        return 0
    # a term belongs to the staff it stands nearest: under its own system
    # it is not over the next one (Take Five, "dim." under the staff)
    tops = {sheet: _systems(root) for sheet, root in _sheet_roots(omr_path)}
    over, under = [], []
    for k, (sh, x, y, _t) in enumerate(terms):
        systems = tops.get(sh) or []
        if not systems:
            continue
        _x0, top, bottom, _il = min(systems, key=lambda s: max(s[1] - y, y - s[2], 0))
        (over if y < top else under).append((sh, x, y, k))
    located = _locate_marks(omr_path, hbars, over, band="above", containing=True)
    located += _locate_marks(omr_path, hbars, under, band="below", containing=True)
    tree = ET.parse(result_path)
    part = tree.getroot().find("part")
    if part is None:
        return 0
    measures = part.findall("measure")
    by_number = _measure_index_by_number(measures)
    placed = 0
    for number, k in located:
        term = terms[k][3]
        bi = by_number.get(number)
        if bi is None:
            continue
        # "poco a poco cresc." kept whole by `place_text` says it too
        if any(term.lower() in (w.text or "").lower()
               for m in measures[max(bi - 1, 0):bi + 2] for w in m.iter("words")):
            continue
        d = ET.Element("direction", placement="above" if any(m[3] == k for m in over) else "below")
        ET.SubElement(ET.SubElement(d, "direction-type"), "words").text = term
        at = 0
        for i, child in enumerate(measures[bi]):
            if child.tag in ("print", "attributes") or (
                    child.tag == "barline" and child.get("location") == "left"):
                at = i + 1
        measures[bi].insert(at, d)
        placed += 1
    if placed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return placed
