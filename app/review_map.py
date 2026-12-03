"""The bar map the web reads from `GET /review/{job_id}`.

The web shows the uploaded PDF with a box on the bar that is playing, and
its Check mode links each bar of the converted score to that bar on the
page (syncsheet-web `lib/conversion/review-data.ts`, which parses what
`build` returns). Every reader measures its bars in pixels of the sheet
picture Audiveris made of each PDF page; this module turns those pixel
boxes into fractions of the page and says which page of the PDF it is.

All checking is here. A reader's map that does not have exactly one entry
per `<measure>` of every part of the returned file is refused (None), and
the caller then answers 404: the web would drop a map of the wrong length
anyway, and one that merely lines up by luck would light the wrong bar.
The melodic path has no map of its own and is aligned measure by measure
(`melodic`, below): a measure it cannot pin gets no box.

The pixel entries every reader writes (`<result>.measures.json`, the
shape `partitura.measure_map` started) carry at least: `sheet_name`
("sheet#3") or `sheet` (0-based sheet index), `system` (its ordinal on
the sheet), `x0`, `x1`, `y_top` (top line of the system's first staff),
`y_bottom` (bottom line of its last staff) and `interline`; `lean` and
`y0` when the system's barlines lean (partitura). An entry of None is a
bar with no place on the page.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

SCHEMA_VERSION = 1
PAGE_BOX = "rendered page, rotation applied"
# How far a box reaches above the system's top line and below its bottom
# one, in staff spaces: stems, beams, ledger notes and chord names sit
# there. The web added this by hand before the service sent boxes.
PAD_INTERLINES = 1.5


def sheets(omr_path: Path) -> dict[str, dict]:
    """{"sheet#N": {"page", "width", "height"}} for every sheet of the
    project that has a picture. `page` is the 1-based page of the PDF the
    sheet was read from (`book.xml` `<sheet><input><number>`). The service
    always keeps the whole book's project: when Audiveris would not export
    the book and it was read page by page, the page projects are deleted
    and the book's own (one sheet per PDF page, unreadable pages marked
    invalid but still numbered) is the one left. The picture is the page
    as rendered with its /Rotate applied, so a pixel over its size is a
    fraction of the page as a PDF viewer shows it."""
    out: dict[str, dict] = {}
    with zipfile.ZipFile(omr_path) as z:
        names = set(z.namelist())
        book = ET.fromstring(z.read("book.xml"))
        for sheet in book.findall("sheet"):
            number = sheet.get("number")
            if not (number or "").isdigit():
                continue
            name = f"sheet#{number}"
            path = f"{name}/{name}.xml"
            if path not in names:
                continue
            picture = _picture(z.read(path))
            if picture is None:
                continue
            page = (sheet.findtext("input/number") or "").strip()
            out[name] = {"page": int(page) if page.isdigit() else int(number),
                         "width": picture[0], "height": picture[1]}
    return out


def _picture(sheet_xml: bytes) -> tuple[int, int] | None:
    """Width and height of the sheet's <picture>, read off the start of
    the file (a sheet's XML runs to megabytes; the picture comes first)."""
    head = sheet_xml[:4096].decode("utf-8", "replace")
    found = re.search(r"<picture\b[^>]*>", head)
    if found is None:
        return None
    tag = found.group(0)
    w = re.search(r'\bwidth="(\d+)"', tag)
    h = re.search(r'\bheight="(\d+)"', tag)
    if not (w and h):
        return None
    return int(w.group(1)), int(h.group(1))


def box(entry: dict, width: float, height: float) -> list[float] | None:
    """[left, top, width, height], each 0..1 of the page, for one pixel
    entry; None when the entry has no usable geometry. The box spans every
    staff of the system, padded PAD_INTERLINES above and below. A system
    that leans has its barlines `lean` pixels further right per pixel
    below `y0`, so the box takes the left-most and right-most edge over
    its height: a little wide, never short."""
    if not (width > 0 and height > 0):
        return None
    try:
        x0, x1 = float(entry["x0"]), float(entry["x1"])
        y_top, y_bottom = float(entry["y_top"]), float(entry["y_bottom"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0, x1, y_top, y_bottom)):
        return None
    if x1 <= x0 or y_bottom <= y_top:
        return None
    lean = _number(entry.get("lean"), 0.0)
    y0 = _number(entry.get("y0"), y_top)
    pad = _number(entry.get("interline"), 0.0) * PAD_INTERLINES
    top, bottom = y_top - pad, y_bottom + pad
    shift_top, shift_bottom = lean * (top - y0), lean * (bottom - y0)
    left = _clamp((x0 + min(shift_top, shift_bottom)) / width)
    right = _clamp((x1 + max(shift_top, shift_bottom)) / width)
    t, b = _clamp(top / height), _clamp(bottom / height)
    if right <= left or b <= t:
        return None
    left, right, t, b = (round(v, 4) for v in (left, right, t, b))
    return [left, t, round(right - left, 4), round(b - t, 4)]


def _number(value, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _clamp(v: float) -> float:
    return min(1.0, max(0.0, v))


def result_measures(result_path: Path) -> list[list[ET.Element]]:
    """The <measure> elements of each part of the result, in file order."""
    root = ET.parse(result_path).getroot()
    return [part.findall("measure") for part in root.findall("part")]


def build(entries: list[dict | None], sheet_info: dict[str, dict],
          result_path: Path, kind: str | None = None,
          engine: str | None = None) -> dict | None:
    """The review JSON for `result_path`, or None when the map cannot be
    trusted for it: its length is not the measure count of every part,
    the bars do not run forward through the pages, or not one bar has a
    place on the page. `sheet_info` is `sheets()` of the project the
    entries were measured on."""
    parts = result_measures(result_path)
    if not parts or len({len(p) for p in parts}) != 1 or len(parts[0]) != len(entries):
        return None
    # A line or page break the result prints must open a system of the
    # map. The count alone can agree by luck: Abba Gold - Clarinet 1 (MS)
    # on the melodic path has 171 measures and 171 map entries, but its
    # last breaks stand two bars from the map's, so its bars are shifted.
    if not printed_breaks(result_path) <= system_starts(entries):
        return None
    return _review(entries, sheet_info, parts[0], kind, engine)


def _review(entries: list[dict | None], sheet_info: dict[str, dict],
            measures: list[ET.Element], kind: str | None,
            engine: str | None) -> dict | None:
    """The review JSON for entries already lined up one per measure, or
    None when the bars go back on the page or none has a place."""
    parts = [measures]
    # Where the map knows its printed multirests (`count`, the melodic
    # path), a measure the result marks <multiple-rest>N must be the first
    # of a printed rest of N.
    for i, measure in enumerate(parts[0]):
        entry = entries[i]
        if entry is None or "count" not in entry:
            continue
        rest = measure.findtext("attributes/measure-style/multiple-rest")
        if rest and rest.strip().isdigit():
            first = i == 0 or entries[i - 1] is not entry
            if not first or int(entry["count"]) != int(rest):
                return None
    bars = []
    system = -1
    last_system_key = None
    last_place = (0, -1)
    for i, (entry, measure) in enumerate(zip(entries, parts[0])):
        number = measure.get("number")
        bar = {"index": i, "number": number if number else None,
               "page": None, "system": None, "box": None}
        bars.append(bar)
        if entry is None:
            continue
        name = entry.get("sheet_name")
        if not name and isinstance(entry.get("sheet"), int):
            name = f"sheet#{entry['sheet'] + 1}"
        info = sheet_info.get(name or "")
        if info is None:
            continue
        found = box(entry, info["width"], info["height"])
        if found is None:
            continue
        key = (name, entry.get("system"))
        if key != last_system_key:
            system += 1
            last_system_key = key
        # bars run forward: page by page, and down each page system by
        # system; a map that goes back has its entries out of order
        place = (info["page"], system)
        if place < last_place:
            return None
        last_place = place
        bar.update(page=info["page"], system=system, box=found)
    if not any(b["box"] for b in bars):
        return None
    return {"schema_version": SCHEMA_VERSION, "kind": kind, "engine": engine,
            "page_box": PAGE_BOX, "checks": [], "bars": bars, "flags": []}


def expand_printed(printed: list[dict]) -> list[dict]:
    """One entry per measure from a list of printed bars, each carrying
    `count` (a printed multi-bar rest of 13 is one bar on the page and 13
    measures): all the measures of one multirest point at its one box."""
    return [e for e in printed for _ in range(max(1, int(e.get("count") or 1)))]


def system_starts(entries: list[dict | None]) -> set[int]:
    """Indexes of the entries that open a system, the first excepted."""
    out, last = set(), None
    for i, e in enumerate(entries):
        if e is None:
            continue
        key = (e.get("sheet_name"), e.get("system"))
        if last is not None and key != last:
            out.add(i)
        last = key
    return out


def printed_breaks(result_path: Path) -> set[int]:
    """Indexes of the result's measures that carry a printed system or
    page break (`<print new-system|new-page="yes">`), the first excepted."""
    out = set()
    for i, m in enumerate(result_measures(result_path)[0]):
        p = m.find("print")
        if i and p is not None and "yes" in (p.get("new-system"), p.get("new-page")):
            out.add(i)
    return out


# ------------------------------------------------------------ melodic path
#
# The melodic path (homr and Audiveris fused by `pipeline.finish`) reads no
# map of its own: the printed bars come from the project
# (`structure_marks.page_measure_map`), and the result rarely has exactly
# one measure per printed bar. Over 27 cached pieces the differences were:
# - an empty measure put back from Audiveris in front of homr's multirest,
#   the multirest Audiveris read as a bar with nothing in it (Abba Gold -
#   Alto Sax 1,2 m.56, the Beethoven Op18-1 parts at most of their rests);
# - a multirest whose count the engines read differently from the map,
#   with the measures that make up the difference written elsewhere
#   (Abba Gold - Clarinet 1 "Fernando", Adele - Drum Set's rests of 8 and 9);
# - a bar one engine split or read twice, or a system read twice
#   (Brit Olam - Piccolo (MS)'s last system, the last bar of Abba Gold -
#   Clarinet 1 (MS));
# - a bar the map does not see: a thin or broken barline (Adele - Alto
#   Sax 1 m.46-51), simile bars an engine reads as several.
# The result's own breaks are no anchors to trust on their own: a measure
# put back lands on either side of one (Abba Gold - Clarinet 1 m.112).
#
# So each measure is aligned to the printed bars over the whole piece by
# what both sides show: the notes' places on the staff against the heads
# Audiveris read inside each printed bar, multirests against printed
# multirests of the same count, and breaks against the starts of printed
# systems. A measure keeps a box only when every alignment that costs
# nearly as little as the best puts it on the same printed bar; one that
# is left out, or could sit on another bar, gets none.

# what a printed bar costs to leave unmatched, and a measure
SKIP_SLOT = 2.5
SKIP_MEASURE = 2.5
# a measure with nothing in it is what the pipeline puts back most often
SKIP_EMPTY = 1.0
# a measure marked as a multirest, or one of the bars it goes on to
# stand for, is one the page printed: leaving it out let Adele - Drum
# Set's rest of 8 slide onto the bar of rest before it
SKIP_REST = 5.0
# a result break where the page has none, or the other way round
BREAK = 1.5
# notes on one side only, rests on the other
ONE_EMPTY = 2.0
# a printed bar Audiveris read nothing in: neither notes nor rests
UNREAD = 1.0
# notes on both sides, none of them on the same staff places
CONTENT = 3.0
# notes in a measure that stands for a bar of a printed multirest
NOTES_IN_REST = 6.0
# a printed multirest whose first measure the result does not mark
REST_NOT_MARKED = 2.0
# alignments within this much of the best are equally believable: a
# measure they put on different printed bars gets no box
MARGIN = 2.0
# Below this share of measures with a box the page and the result are too
# far apart for the boxes that remain to be worth showing (Charles
# Aznavour - Percussion 1: a page of simile bars the engines read as more
# bars than are printed).
MIN_PLACED = 0.6

_STEPS = "CDEFGAB"
_INF = float("inf")


def melodic(printed: list[dict], omr_path: Path, result_path: Path,
            kind: str | None = None, engine: str | None = None) -> dict | None:
    """The review JSON for a melodic result, from the printed bars of
    `page_measure_map` (one entry per printed bar, a multirest carrying its
    `count`). Measures that cannot be pinned to a printed bar get no box;
    None when the bars run back on the page or too few have a place."""
    measures = result_measures(result_path)
    if not measures or len({len(p) for p in measures}) != 1 or not measures[0]:
        return None
    if not printed:
        return None
    placed = align(printed, printed_ink(omr_path, printed),
                   measure_features(measures[0]))
    if sum(k is not None for k in placed) < MIN_PLACED * len(placed):
        return None
    # each printed bar once, a multirest once per bar it stands for, in order
    seen = [k for k in placed if k is not None]
    for a, b in zip(seen, seen[1:]):
        if b < a:
            return None
    for k in set(seen):
        if seen.count(k) > max(1, int(printed[k].get("count") or 1)):
            return None
    entries = [printed[k] if k is not None else None for k in placed]
    return _review(entries, sheets(omr_path), measures[0], kind, engine)


def printed_ink(omr_path: Path, printed: list[dict]) -> list[dict]:
    """Per printed bar what Audiveris read in it: `places`, its heads'
    staff places in steps down from the staff's middle line (their
    `pitch`), and `rests`, how many rest glyphs. A bar with neither is one
    it could not read, not an empty one: it missed both whole notes of
    Abba Gold - Trombone 1 m.101-102."""
    by_sheet: dict[str, list[int]] = {}
    for k, e in enumerate(printed):
        by_sheet.setdefault(e["sheet_name"], []).append(k)
    out = [{"places": [], "rests": 0} for _ in printed]
    with zipfile.ZipFile(omr_path) as z:
        for name, bars in by_sheet.items():
            root = ET.fromstring(z.read(f"{name}/{name}.xml").decode("utf-8", "replace"))
            systems = list(root.iter("system"))
            for k in bars:
                e = printed[k]
                if not 0 <= e["system"] < len(systems):
                    continue
                reach = 3 * float(e["interline"])
                for glyph in systems[e["system"]].iter():
                    if glyph.tag not in ("head", "rest"):
                        continue
                    bounds = glyph.find("bounds")
                    try:
                        x = float(bounds.get("x")) + float(bounds.get("w")) / 2
                        y = float(bounds.get("y")) + float(bounds.get("h")) / 2
                        place = (-int(round(float(glyph.get("pitch"))))
                                 if glyph.tag == "head" else 0)
                    except (AttributeError, TypeError, ValueError):
                        continue
                    if not (e["x0"] <= x < e["x1"]
                            and e["y_top"] - reach <= y <= e["y_bottom"] + reach):
                        continue
                    if glyph.tag == "head":
                        out[k]["places"].append(place)
                    else:
                        out[k]["rests"] += 1
    return out


def _middle_line(sign: str, line: int, octave_change: int) -> int:
    """The diatonic step (C0 = 0) on a clef's staff's middle line."""
    if sign not in ("G", "F", "C"):
        sign, line = "G", 2
    on_line = {"G": 4 * 7 + 4, "F": 3 * 7 + 3, "C": 4 * 7}[sign]
    return on_line + 2 * (3 - line) + 7 * octave_change


def _int(text: str | None, default: int) -> int:
    try:
        return int((text or "").strip())
    except ValueError:
        return default


def measure_features(measures: list[ET.Element]) -> list[dict]:
    """Per measure: `rest` (its <multiple-rest> count, 0 if none),
    `in_rest` (one of the bars a multirest before it stands for), `places`
    (each sounding note's staff place, the same scale as `printed_ink`),
    `empty` (no note at all) and `break` (it prints a system or page
    break)."""
    out = []
    # each staff's middle line, by its clef: a piano's left hand is read
    # in its own bass clef, as Audiveris reads its heads on its own staff
    middle: dict[str, int] = {}
    left = 0  # bars the last multirest still stands for
    for m in measures:
        for clef in m.iter("clef"):
            middle[clef.get("number") or "1"] = _middle_line(
                (clef.findtext("sign") or "G").strip(), _int(clef.findtext("line"), 2),
                _int(clef.findtext("clef-octave-change"), 0))
        places = []
        notes = m.findall("note")
        for n in notes:
            step = (n.findtext("pitch/step") or n.findtext("unpitched/display-step") or "").strip()
            octave = n.findtext("pitch/octave") or n.findtext("unpitched/display-octave")
            staff = (n.findtext("staff") or "1").strip()
            if n.find("rest") is None and step in _STEPS and octave is not None:
                places.append(_STEPS.index(step) + 7 * _int(octave, 4)
                              - middle.get(staff, _middle_line("G", 2, 0)))
        p = m.find("print")
        rest = _int(m.findtext("attributes/measure-style/multiple-rest"), 0)
        if rest:
            left = rest
        left -= 1
        out.append({"rest": rest, "in_rest": not rest and left >= 0,
                    "places": places, "empty": not notes,
                    "break": p is not None and "yes" in (p.get("new-system"),
                                                         p.get("new-page"))})
    return out


def _alike(a: list[int], b: list[int]) -> float:
    """How much two bars' staff places agree, 0..1."""
    left: dict[int, int] = {}
    for x in a:
        left[x] = left.get(x, 0) + 1
    common = 0
    for x in b:
        if left.get(x, 0):
            left[x] -= 1
            common += 1
    return 2 * common / (len(a) + len(b))


def align(printed: list[dict], ink: list[dict],
          features: list[dict]) -> list[int | None]:
    """Per measure, the index of the printed bar it is pinned to, or None.

    A measure is matched to one bar a printed bar stands for (a multirest
    of 5 stands for 5), or left out; a printed bar may go unmatched too.
    Every way of doing so is costed (the constants above) and a measure is
    pinned only when all ways within MARGIN of the cheapest agree on it."""
    slots = []  # (printed bar, first of its bars, opens a system)
    last = None
    for k, e in enumerate(printed):
        system = (e["sheet_name"], e["system"])
        for c in range(max(1, int(e.get("count") or 1))):
            slots.append((k, c == 0, c == 0 and system != last))
        last = system
    n, m = len(features), len(slots)

    def match(i: int, j: int) -> float:
        f = features[i]
        k, first, opens = slots[j]
        count = max(1, int(printed[k].get("count") or 1))
        cost = 0.0
        if count > 1:
            if f["places"]:
                cost += NOTES_IN_REST
            if first and f["rest"] and f["rest"] != count:
                return _INF
            if not first and f["rest"]:
                return _INF
            if first and not f["rest"]:
                cost += REST_NOT_MARKED
        else:
            if f["rest"]:
                return _INF
            a, b = f["places"], ink[k]["places"]
            if a and b:
                cost += CONTENT * (1 - _alike(a, b))
            elif not (b or ink[k]["rests"]):
                cost += UNREAD
            elif a or b:
                cost += ONE_EMPTY
        if (i or j) and f["break"] != opens:
            cost += BREAK
        return cost

    def skip(i: int) -> float:
        if features[i]["rest"] or features[i]["in_rest"]:
            return SKIP_REST
        return SKIP_EMPTY if features[i]["empty"] else SKIP_MEASURE

    # measures and bars this far apart are never matched: the pieces differ
    # by at most a few dozen bars, and it keeps a 950-bar quartet part fast
    band = abs(n - m) + 80
    costs: dict[tuple[int, int], float] = {}

    def cost(i: int, j: int) -> float:
        if (i, j) not in costs:
            costs[(i, j)] = match(i, j)
        return costs[(i, j)]

    ahead = [[_INF] * (m + 1) for _ in range(n + 1)]  # cheapest to reach (i, j)
    ahead[0][0] = 0.0
    for i in range(n + 1):
        row = ahead[i]
        for j in range(max(0, i - band), min(m, i + band) + 1):
            v = row[j]
            if v == _INF:
                continue
            if i < n:
                if j < m:
                    ahead[i + 1][j + 1] = min(ahead[i + 1][j + 1], v + cost(i, j))
                ahead[i + 1][j] = min(ahead[i + 1][j], v + skip(i))
            if j < m:
                row[j + 1] = min(row[j + 1], v + SKIP_SLOT)
    behind = [[_INF] * (m + 1) for _ in range(n + 1)]  # cheapest from (i, j) on
    behind[n][m] = 0.0
    for i in range(n, -1, -1):
        row = behind[i]
        for j in range(min(m, i + band), max(0, i - band) - 1, -1):
            best = row[j]
            if i < n and j < m and behind[i + 1][j + 1] < _INF:
                best = min(best, cost(i, j) + behind[i + 1][j + 1])
            if i < n:
                best = min(best, skip(i) + behind[i + 1][j])
            if j < m:
                best = min(best, SKIP_SLOT + row[j + 1])
            row[j] = best
    out: list[int | None] = []
    for i in range(n):
        span = range(max(0, i - band), min(m, i + band) + 1)
        matched = [(ahead[i][j] + cost(i, j) + behind[i + 1][j + 1], slots[j][0])
                   for j in span if j < m and ahead[i][j] < _INF
                   and behind[i + 1][j + 1] < _INF]
        left_out = min((ahead[i][j] + skip(i) + behind[i + 1][j] for j in span
                        if ahead[i][j] < _INF), default=_INF)
        best = min([c for c, _ in matched] + [left_out])
        bars = {k for c, k in matched if c < best + MARGIN}
        out.append(bars.pop() if len(bars) == 1 and left_out >= best + MARGIN else None)
    return out
