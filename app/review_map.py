"""The bar map the web reads from `GET /review/{job_id}`.

The web shows the uploaded PDF with a box on the bar that is playing, and
its Check mode links each bar of the converted score to that bar on the
page (syncsheet-web `lib/conversion/review-data.ts`, which parses what
`build` returns). Every reader measures its bars in pixels of the sheet
picture Audiveris made of each PDF page; this module turns those pixel
boxes into fractions of the page and says which page of the PDF it is.

All checking is here. A map that does not have exactly one entry per
`<measure>` of every part of the returned file is refused (None), and the
caller then answers 404: the web would drop a map of the wrong length
anyway, and one that merely lines up by luck would light the wrong bar.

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
