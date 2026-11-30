#!/usr/bin/env python
"""Recover the printed header and footer text - including Hebrew - into
the MusicXML.

Audiveris's legacy OCR garbles titles and CRASHES on right-to-left text, so
converted files lose the very words a musician recognizes the chart by.
LSTM Tesseract (eng+heb) reads page 1 instead: every line above the first
system (centre, left and right blocks) and the copyright lines under the
last one. Each line is read on its own, many times, and kept only when
the reads agree (see `_read_line`). A kept line is classified - title,
subtitle, composer, arranger, lyricist, date, rights, part name - and
written where notation programs look for it: `work-title`, the
`identification` creators and rights, and a positioned `<credit>` with
its `credit-type`, justified where the page prints it.

Used by the pipeline; also runnable alone:
    .venv-homr/bin/python fix_titles.py <page_001.png> <result.musicxml>
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

TESSERACT = os.environ.get("TESSERACT_BIN", "/opt/homebrew/bin/tesseract")
TESSDATA = Path(os.environ.get(
    "TESSDATA_DIR",
    Path(__file__).resolve().parent.parent / "local_bench" / "tools" / "tessdata"))

_WORD_RE = re.compile(r"[A-Za-zÀ-ɏ֐-׿]{2,}")


@dataclass
class PageLine:
    """One printed line of page text, read and classified."""
    text: str
    box: tuple[int, int, int, int]  # page pixels
    kind: str        # title, subtitle, composer, arranger, lyricist, date,
                     # rights, part name
    justify: str     # left, center, right: where the page prints it
    name: str = ""   # the person, for composer/arranger/lyricist


# --------------------------------------------------------------------------- #
# Where the text is: the page above the first staff and below the last.
# --------------------------------------------------------------------------- #

# Words within this many interlines above the first staff are the
# staff's own (tempo, character, instrument cues), not the page header.
HEADER_GAP_IL = 2.5
# A row is part of a staff line when this share of the page width is ink.
STAFF_ROW_INK = 0.3


def _staff_rows(page) -> tuple[int | None, float, int | None]:
    """(top row of the first staff, its interline, bottom row of the last
    staff). A staff is five long ink rows, evenly spaced; a ruled box
    (a boxed copyright notice) is not one. None where no staff is found."""
    import numpy as np

    ink = (np.asarray(page) < 128).mean(axis=1)
    rows = np.nonzero(ink > STAFF_ROW_INK)[0]
    lines: list[list[int]] = []
    for r in rows:
        if lines and r - lines[-1][1] <= 2:
            lines[-1][1] = r
        else:
            lines.append([int(r), int(r)])
    mids = [(a + b) / 2 for a, b in lines]
    staves = []
    i = 0
    while i + 4 < len(mids):
        gaps = np.diff(mids[i:i + 5])
        if gaps.min() > 3 and gaps.max() <= 1.25 * gaps.min():
            staves.append((lines[i][0], lines[i + 4][1], float(np.median(gaps))))
            i += 5
        else:
            i += 1
    if not staves:
        return None, 0.0, None
    return staves[0][0], staves[0][2], staves[-1][1]


def _segment_lines(image, oy: int = 0) -> list[dict]:
    """Printed lines in `image` (a full-width strip whose top is page row
    `oy`): words tesseract finds in block and sparse mode, joined into
    lines by overlap in height and closeness along the row. Each line is
    {"box": page pixels, "text": a quick reading, "hebrew": bool}."""
    words = []
    for psm in ("3", "11"):
        for w, _, _, (left, top, width, height) in _tsv_words(image, "eng+heb", psm):
            if height < 8 or width < 4:
                continue
            words.append((left, top, left + width, top + height, w))
    parent = list(range(len(words)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(words):
        for j in range(i + 1, len(words)):
            b = words[j]
            low = min(a[3] - a[1], b[3] - b[1])
            high = max(a[3] - a[1], b[3] - b[1])
            if min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * low or high > 2.2 * low:
                continue
            if max(a[0], b[0]) - min(a[2], b[2]) <= 1.5 * high:
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i, w in enumerate(words):
        groups.setdefault(find(i), []).append(w)
    out = []
    for group in groups.values():
        box = (min(w[0] for w in group), min(w[1] for w in group) + oy,
               max(w[2] for w in group), max(w[3] for w in group) + oy)
        # the reading of one pass, in its own order, for the cheap checks
        text = " ".join(dict.fromkeys(w[4] for w in group))
        letters = [c for c in text if c.isalpha()]
        hebrew = sum("֐" <= c <= "׿" for c in letters)
        out.append({"box": box, "text": text, "hebrew": hebrew > len(letters) - hebrew})
    return sorted(out, key=lambda line: (line["box"][1], line["box"][0]))


def _wordy(text: str) -> bool:
    """A line of words, not OCR debris from noteheads and beams: some
    real words, most of the line letters and digits (a date is a line
    too: "Sep. 2018")."""
    words = _WORD_RE.findall(text)
    letters = sum(len(w) for w in words)
    digits = sum(c.isdigit() for c in text)
    solid = len(text.replace(" ", ""))
    return bool(words) and letters + digits >= 6 and letters >= 3 \
        and (letters + digits) / max(solid, 1) >= 0.6


def _may_be_text(text: str) -> bool:
    """Worth a careful read: a page pass's quick reading of a line with a
    few letters or digits in it. Small or stylised print reads as junk in
    a page pass ("Aee. 080 17" for "Arr. - Rafi Krauz") and is only told
    apart from debris by the line's own reads."""
    return sum(c.isalnum() for c in text) >= 3


# --------------------------------------------------------------------------- #
# Reading one line: a vote of many reads.
# --------------------------------------------------------------------------- #

# The heights (pixels) a title line is scaled to before it is read, and
# the thickening (max-filter sizes) applied first: a display font reads
# differently at each, and the reads are put to a vote.
READ_HEIGHTS = (24, 32, 40, 48, 64)
READ_THICKEN = (1, 3, 5)
# A word of the title must win the vote with at least this share of the
# reads, or the line is not trusted.
TITLE_AGREEMENT = 0.3
# Any other header or footer line is held to more: its words must win
# this share of the reads. A credit line is smaller print than the title
# and a misread of it ("Sep. 2013") is as confident as the truth.
LINE_AGREEMENT = 0.4


def _read_line(page, box, agreement: float = TITLE_AGREEMENT,
               hebrew: bool | None = None, second: str = "",
               glyphs: list[dict] | None = None, plain: bool = False,
               whole: bool = False, rules: bool = False) -> str | None:
    """Read one printed line on its own (single-line mode). One read of a
    display font is unreliable, and tesseract's own confidence is too (it
    is often sure of a wrong letter), so the line is read at several
    heights and stroke weights, in English and English plus Hebrew, and
    each word goes to the reading most of them agree on. A read that mixes
    the two scripts is a misread and gets no vote; so is a Latin read of a
    line known to be Hebrew (`hebrew` True), which is read in Hebrew and
    English plus Hebrew instead. So is a read the ink contradicts: with
    the line's `glyphs` (see `_glyphs`), a letter or digit whose shape has
    a set number of holes ("8" two, "3" none, "R" one, "E" none) must
    not meet a glyph with more. A word that wins too few of the reads is
    still trusted when `second`, an independent reading of the same line
    (the page-wide pass), has the very same word; otherwise the line is
    not trusted and None is returned. `plain` reads a clean redrawn line
    (see `_as_full_caps`) at more heights, unthickened, in English.
    `whole` votes whole lines instead of words (see `_whole_line_vote`);
    `rules` whites out ruled lines round the text first (`_without_rules`)."""
    from collections import Counter

    from PIL import Image, ImageFilter

    x0, y0, x1, y1 = box
    # a redrawn line has white all round; tesseract reads it best with a
    # wide margin
    pad = max(4, (y1 - y0) // (1 if plain else 4))
    left = max(0, x0 - pad)
    crop = page.crop((left, max(0, y0 - pad),
                      min(page.width, x1 + pad), min(page.height, y1 + pad)))
    if rules:
        crop = _without_rules(crop, y1 - y0)
        crop = _own_ink(crop, y0 - max(0, y0 - pad), y1 - y0)
    if plain:
        langs, heights, thicken = ("eng",), PLAIN_HEIGHTS, (1,)
    else:
        langs = ("heb", "eng+heb") if hebrew else ("eng", "eng+heb")
        heights, thicken = READ_HEIGHTS, READ_THICKEN
    reads = []
    for height in heights:
        scale = height / max(1, y1 - y0)
        for size in thicken:
            image = crop.filter(ImageFilter.MaxFilter(size)) if size > 1 else crop
            image = image.resize((max(1, int(image.width * scale)),
                                  max(1, int(image.height * scale))), Image.LANCZOS)
            for lang in langs:
                found = _line_words(image, lang)
                words = [w for w, _ in found]
                if whole and words and not _covers_ink(image, [b for _, b in found]):
                    continue  # part of the line went unread ("Rep Ten" of "Rep_Ten_Durães")
                letters = [c for w in words for c in w if c.isalpha()]
                is_hebrew = any("\u0590" <= c <= "\u05ff" for c in letters)
                latin = any(c.isascii() for c in letters)
                if not words or (is_hebrew and latin) or (hebrew and latin):
                    continue
                # each word's box, in the line's own pixels (as `glyphs`);
                # a redrawn line (`plain`) has pixels of its own
                boxes = [((b[0] / scale + left - x0), (b[2] / scale + left - x0))
                         for _, b in found]
                if glyphs and not _holes_agree(words, glyphs, boxes if rules else None):
                    continue
                reads.append(words)
    if not reads:
        return None
    if whole:
        return _whole_line_vote(reads)
    count = Counter(len(r) for r in reads).most_common(1)[0][0]
    reads = [r for r in reads if len(r) == count]
    # a whole read per vote; case aside, so "To" and "TO" agree
    title = []
    for i in range(count):
        votes = Counter(r[i].lower() for r in reads)
        word, n = votes.most_common(1)[0]
        if n < agreement * len(reads) and len(word) > 1 \
                and word not in second.lower().split():
            return None
        forms = Counter(r[i] for r in reads if r[i].lower() == word)
        title.append(forms.most_common(1)[0][0])
    return " ".join(title) or None


# A whole-line vote is won by a reading that at least this many reads
# give letter for letter, this share of the reads that hold any letter or
# digit, and this many times as many reads as any other reading.
WHOLE_LINE_VOTES = 3
WHOLE_LINE_SHARE = 0.25
WHOLE_LINE_LEAD = 2.0


def _whole_line_vote(reads: list[list[str]]) -> str | None:
    """The reading most reads give, letter for letter (spacing, case and
    punctuation aside), or None when it is not far enough ahead. A credit
    line is smaller print than a title and a misread of one word ("1979"
    for "1976", "Mdrguez" for "Marquez") is as confident as the truth; a
    word-by-word vote lets such a word through on a split field, a
    whole-line vote needs the same line from many independent reads. Of
    the winning reads, the form with the most punctuation is written
    (tesseract drops a colon far more often than it invents one)."""
    from collections import Counter

    keyed = [(_key("".join(r)), r) for r in reads]
    keyed = [(k, r) for k, r in keyed if k]
    if not keyed:
        return None
    ranked = Counter(k for k, _ in keyed).most_common(2)
    best, votes = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0
    if votes < WHOLE_LINE_VOTES or votes < WHOLE_LINE_SHARE * len(keyed) \
            or votes < WHOLE_LINE_LEAD * runner:
        return None
    forms = Counter(" ".join(r) for k, r in keyed if k == best)
    top = max(forms.values())
    return max((f for f, n in forms.items() if n == top), key=len)


# The heights a redrawn small-caps line is read at (see `_read_line`).
PLAIN_HEIGHTS = (20, 24, 28, 36, 48, 56, 64, 80, 96, 128)
# Holes (closed counters) in a letter or digit whose count does not
# change from font to font. Letters missing here ("4", "a", "e", "g")
# vary and are not checked.
_HOLES = {**{c: 0 for c in "CEFGHIJKLMNSTUVWXYZcfhijklmnrstuvwxyz12357"},
          **{c: 1 for c in "ADOPQRbdopq069"}, "B": 2, "8": 2}
# Lower-case letters that stand no taller than the x-height, and ones
# that rise to the capitals: an "i" read off an "l" ("Stockhoim") meets a
# glyph of the wrong height.
_X_HEIGHT = set("acemnorsuvwxz") | {"i"}
_ASCENDING = set("bdhkl")


def _holes_agree(words: list[str], glyphs: list[dict],
                 boxes: list[tuple[float, float]] | None = None) -> bool:
    """False when a read contradicts the ink: a word's letters and digits
    lined up with the glyphs of the same printed word, one to one, and a
    letter whose hole count is fixed meets a glyph with more holes (a
    "3" read off an "8", an "E" off an "R"; fewer is no contradiction, as
    bold print and scans fill small counters in), or
    a capital Q meets a glyph that does not reach below the baseline.
    With `boxes` (each word's x span in the line's pixels) a word is
    lined up with the glyphs inside its own box, a slash counted as the
    glyph it prints, and a lower-case letter must also stand as tall as
    its kind: an x-height letter on a full-height glyph, or an ascender on
    a short one, is a misread. Without them the words are lined up with
    the printed words in order.
    Words that do not line up (touching letters, a descender, a word
    split otherwise) are not judged, nor is a line in an outlined or
    textured font (a glyph with more than two holes)."""
    if any(g["holes"] > 2 for g in glyphs):
        return True  # an outlined or textured font: its holes say nothing
    if boxes is not None:
        pairs = []
        for word, (left, right) in zip(words, boxes):
            if not any(c.isalnum() for c in word):
                continue
            pairs.append(([c for c in word if c.isalnum() or c == "/"],
                          [g for g in glyphs if g["kind"] != "mark"
                           and left <= g["x"] + g["w"] / 2 <= right]))
    else:
        ink = _ink_words(glyphs)
        read = [w for w in words if any(c.isalnum() for c in w)]
        if len(ink) != len(read):
            return True
        pairs = [([c for c in word if c.isalnum()],
                  [g for g in glyph_word if g["kind"] != "mark"])
                 for word, glyph_word in zip(read, ink)]
    for chars, shapes in pairs:
        if len(chars) != len(shapes):
            continue
        for c, g in zip(chars, shapes):
            if c == "Q" and g["drop"] <= 0:
                return False  # a Q's tail crosses the baseline; this ink sits on it
            if boxes is not None and ((c in _X_HEIGHT and g["kind"] == "cap")
                                      or (c in _ASCENDING and g["kind"] == "small")):
                return False
            want = _HOLES.get(c)
            if want is None or g["holes"] == want:
                continue
            if g["holes"] > want:
                return False
    return True


def _own_ink(crop, top: int, height: int):
    """The crop of one line with the ink of the lines above and below
    whited out: a piece of ink less than half of it inside the line's own
    rows (`top`, `height` in the crop) belongs to a neighbour. Copyright
    lines stand a few pixels apart, and a neighbour's descenders read as
    letters ("ו" off a "p")."""
    import cv2
    import numpy as np
    from PIL import Image

    gray = np.asarray(crop).copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 128).astype(np.uint8), 8)
    for i in range(1, n):
        y, h = stats[i][1], stats[i][3]
        if min(y + h, top + height) - max(y, top) < 0.5 * h:
            gray[labels == i] = 255
    return Image.fromarray(gray)


def _without_rules(crop, line_height: int):
    """The crop with ruled lines whited out: the frame of a boxed line (a
    boxed copyright notice, a boxed part label) and underlines. A row run
    of ink longer than three line heights is a rule, so is a column run
    taller than the line itself. Tesseract reads a frame as letters."""
    import numpy as np
    from PIL import Image

    gray = np.asarray(crop).copy()
    ink = gray < 128

    def long_runs(mask, at_least):
        out = np.zeros_like(mask)
        for i, row in enumerate(mask):
            edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            for start, end in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
                if end - start >= at_least:
                    out[i, start:end] = True
        return out

    rules = long_runs(ink, 3 * line_height) | long_runs(ink.T, 1.2 * line_height).T
    gray[rules] = 255
    return Image.fromarray(gray)


def _header_bottom(page) -> int:
    """The row HEADER_GAP_IL interlines above the first staff (five long
    ink rows, evenly spaced), or the top 16% of the page when no staff
    starts there."""
    import numpy as np

    limit = int(page.height * 0.16)
    ink = (np.asarray(page) < 128).mean(axis=1)[:int(page.height * 0.4)]
    rows = np.nonzero(ink > 0.4)[0]
    # runs of adjacent rows are one line each (a line is a few px thick)
    lines = []
    for r in rows:
        if lines and r - lines[-1][1] <= 2:
            lines[-1][1] = r
        else:
            lines.append([r, r])
    tops = [(a + b) / 2 for a, b in lines]
    for i in range(len(tops) - 4):
        gaps = np.diff(tops[i:i + 5])
        if gaps.min() > 3 and gaps.max() <= 1.25 * gaps.min():
            il = float(np.median(gaps))
            cut = max(20, min(limit, int(lines[i][0] - HEADER_GAP_IL * il)))
            # never through a line of text: on to the next blank row
            rows_ink = (np.asarray(page) < 128)[:, :].any(axis=1)
            while cut < lines[i][0] - 2 and rows_ink[cut]:
                cut += 1
            return cut
    return limit


def _tallest_line(strip):
    """The tallest centred OCR line in the strip (the printed title): its
    text and its box (x0, y0, x1, y1) in strip pixels, which are the
    page's own since the strip starts at the page's top-left corner."""
    lines = {}
    for word, _, key, (left, top, width, height) in _tsv_words(strip, "eng+heb", "11"):
        lines.setdefault(key, []).append((height, word, (left, top, left + width,
                                                         top + height)))
    best, best_height = None, 0
    for words in lines.values():
        text = " ".join(w for _, w, _ in words)
        if len(_WORD_RE.findall(text)) < 1:
            continue
        height = sorted(h for h, _, _ in words)[len(words) // 2]
        box = (min(b[0] for _, _, b in words), min(b[1] for _, _, b in words),
               max(b[2] for _, _, b in words), max(b[3] for _, _, b in words))
        # a short title ("Mein!") is still a title; two letters are debris
        if (height > best_height and _centred(box, strip.width)
                and sum(c.isalpha() for _, w, _ in words for c in w) >= 4):
            best, best_height = (text, box), height
    return best


def _centred(box, page_width: int) -> bool:
    """A title is centred: its middle within a tenth of the page width of
    the page's middle (a part label or arranger line sits to one side)."""
    x0, _, x1, _ = box
    return abs((x0 + x1) / 2 - page_width / 2) <= page_width * 0.1


# A credit-line read must span this share of the line's ink, end to end.
READ_COVERS_INK = 0.85


def _line_words(image, lang: str) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Tesseract's single-line reading: each word and its box."""
    return [(w, (l, t, l + ww, t + hh))
            for w, _, _, (l, t, ww, hh) in _tsv_words(image, lang, "7b")]


def _covers_ink(image, boxes) -> bool:
    """True when the words read span the line's ink from its first inked
    column to its last (within READ_COVERS_INK); a read that silently
    left a word out does not."""
    import numpy as np

    cols = np.nonzero((np.asarray(image) < 128).any(axis=0))[0]
    if not len(cols) or not boxes:
        return False
    ink = cols[-1] - cols[0] + 1
    span = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    return span >= READ_COVERS_INK * ink


def _tsv_words(image, lang: str, psm: str) -> list[tuple[str, float, tuple]]:
    """Tesseract's words with confidence and (page, block, par, line) key."""
    boxes = psm.endswith("b")  # "7b": single-line mode, with the boxes
    psm = psm.rstrip("b")
    proc = subprocess.run(
        [TESSERACT, "stdin", "stdout", "-l", lang, "--psm", psm, "tsv"],
        input=_png_bytes(image), capture_output=True, timeout=180,
        env={**os.environ, "TESSDATA_PREFIX": str(TESSDATA)},
    )
    words = []
    for r in proc.stdout.decode("utf-8", "replace").splitlines()[1:]:
        r = r.split("\t")
        if len(r) < 12 or not r[11].strip():
            continue
        words.append((r[11].strip(), float(r[10]), tuple(r[1:5]),
                      tuple(int(v) for v in r[6:10])))
    return [(w, c, k) for w, c, k, _ in words] if psm == "7" and not boxes else words


# --------------------------------------------------------------------------- #
# Small capitals, decided from the ink.
# --------------------------------------------------------------------------- #

# A small capital stands this share of a full capital's height; lower
# case x-height letters stand lower (0.6-0.77 in the fonts measured), and
# their ascenders and descenders break the two-height pattern anyway.
SMALL_CAP_RATIO = (0.78, 0.92)
# Small capitals are all one height: the spread of their heights, as a
# share of the capital height, stays under this.
SMALL_CAP_SPREAD = 0.04


def _glyphs(page, box) -> list[dict]:
    """The ink components of a line, left to right, each classed by its
    height against the line's capitals: "cap" (full height on the
    baseline), "small" (shorter, on the baseline), "mark" (punctuation, a
    hyphen, anything off the baseline)."""
    import cv2
    import numpy as np

    ink = (np.asarray(page.crop(box)) < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    # (x, y, w, h, label) of each piece of ink big enough to be a glyph
    comps = [tuple(int(v) for v in stats[i][:4]) + (i,) for i in range(1, n)
             if stats[i][4] >= 6]
    if not comps:
        return []
    # the capital height: the tallest heights of the line, a tall stray
    # (a bracket, a stroke of a staff) aside
    heights = np.array([c[3] for c in comps])
    top = float(np.percentile(heights, 95))
    cap = float(np.median(heights[(heights >= 0.9 * top) & (heights <= 1.1 * top)]))
    letters = [c for c in comps if 0.4 * cap <= c[3] <= 1.3 * cap]
    base = float(np.median([c[1] + c[3] for c in letters])) if letters else 0.0
    out = []
    for x, y, w, h, label in sorted(comps, key=lambda c: c[0]):
        on_base = abs(y + h - base) <= 0.12 * cap and h <= 1.3 * cap
        kind = ("cap" if on_base and h >= 0.88 * cap
                else "small" if on_base and h >= 0.45 * cap else "mark")
        out.append({"x": x, "y": y, "w": w, "h": h, "kind": kind,
                    "holes": _count_holes(labels[y:y + h, x:x + w] == label),
                    "below": y + h > base + 0.15 * cap and h >= 0.4 * cap,
                    "drop": y + h - base,
                    "cap": cap, "base": base})
    return out


def _count_holes(mask) -> int:
    """Closed counters in one glyph: background pieces it encloses."""
    import cv2
    import numpy as np

    background = 1 - np.pad(mask.astype(np.uint8), 1)
    n, _, stats, _ = cv2.connectedComponentsWithStats(background, 4)
    rows, cols = background.shape
    return sum(1 for i in range(1, n)
               if stats[i][4] >= 4 and stats[i][0] > 0 and stats[i][1] > 0
               and stats[i][0] + stats[i][2] < cols and stats[i][1] + stats[i][3] < rows)


def _small_caps_ink(glyphs: list[dict]) -> bool:
    """The ink of a small-capitals line: full capitals and shorter
    letters, the shorter ones all one height in the small-capital
    band, and nothing hanging below the baseline (lower case has
    descenders; small capitals have none). Two shorter letters are
    enough ("Sep." has two) because the reading must then also come out
    all in capitals once the heights are evened."""
    import numpy as np

    caps = [g for g in glyphs if g["kind"] == "cap"]
    small = [g for g in glyphs if g["kind"] == "small"]
    if not caps or len(small) < 2 or any(g["below"] for g in glyphs):
        return False
    cap = caps[0]["cap"]
    ratio = float(np.median([g["h"] for g in small])) / cap
    spread = float(np.std([g["h"] for g in small])) / cap
    return SMALL_CAP_RATIO[0] <= ratio <= SMALL_CAP_RATIO[1] and spread <= SMALL_CAP_SPREAD


def _case_flips(text: str) -> bool:
    """A word whose letters flip case three times or more ("cAAlcAro"):
    no printed word does that ("McCARTNEY" flips twice), a misread of
    capitals does."""
    for word in re.findall(r"[^\W\d_]+", text):  # "Shem-Tov" is two words
        cases = [c.isupper() for c in word]
        if sum(a != b for a, b in zip(cases, cases[1:])) >= 3:
            return True
    return False


def _capitals_ink(glyphs: list[dict]) -> bool:
    """The ink of a line in capitals: at least four letters, every one
    the full height on the baseline, nothing hanging below it. Lower
    case always has short letters, small capitals have them too."""
    letters = [g for g in glyphs if g["kind"] != "mark"]
    return len(letters) >= 4 and all(g["kind"] == "cap" for g in letters) \
        and not any(g["below"] for g in glyphs)


def _as_full_caps(page, box, glyphs: list[dict]):
    """The line redrawn with every small capital scaled up to a full
    capital, so tesseract reads one font height (it reads a small-caps
    font as a muddle of cases and misread letters: "TeisUTE To"). Returns
    the redrawn line on a white margin and the line's box in it."""
    import cv2
    import numpy as np
    from PIL import Image

    x0, y0, x1, y1 = box
    src = (np.asarray(page.crop(box)) < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(src, 8)
    by_x = {}
    for i in range(1, n):
        by_x.setdefault((int(stats[i][0]), int(stats[i][1])), i)
    cap = glyphs[0]["cap"]
    base = glyphs[0]["base"]
    grow = sum(int(g["w"] * cap / g["h"]) - g["w"] for g in glyphs if g["kind"] == "small")
    top_room = int(cap)
    out = np.zeros((src.shape[0] + top_room, src.shape[1] + grow + 4), np.uint8)
    shift = 0
    for g in glyphs:
        i = by_x.get((g["x"], g["y"]))
        if i is None:
            continue
        x, y, w, h = g["x"], g["y"], g["w"], g["h"]
        mask = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        if g["kind"] == "small":
            new_w = max(1, int(w * cap / h))
            mask = cv2.resize(mask, (new_w, int(cap)), interpolation=cv2.INTER_NEAREST)
            top = int(base - cap) + top_room
            out[top:top + mask.shape[0], x + shift:x + shift + new_w] |= mask
            shift += new_w - w
        else:
            out[y + top_room:y + top_room + h, x + shift:x + shift + w] |= mask
    ys, xs = np.nonzero(out)
    if not len(ys):
        return page, box
    pad = 40
    tight = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    canvas = np.zeros((tight.shape[0] + 2 * pad, tight.shape[1] + 2 * pad), np.uint8)
    canvas[pad:pad + tight.shape[0], pad:pad + tight.shape[1]] = tight
    image = Image.fromarray(np.where(canvas > 0, 0, 255).astype(np.uint8))
    return image, (pad, pad, pad + tight.shape[1], pad + tight.shape[0])


def _ink_words(glyphs: list[dict]) -> list[list[dict]]:
    """The glyphs grouped into printed words by the wider gaps between
    them, punctuation that stands apart (a lone hyphen) dropped."""
    if not glyphs:
        return []
    cap = glyphs[0]["cap"]
    words: list[list[dict]] = [[glyphs[0]]]
    for g in glyphs[1:]:
        prev = words[-1][-1]
        if g["x"] - (prev["x"] + prev["w"]) > 0.3 * cap:
            words.append([g])
        else:
            words[-1].append(g)
    return [w for w in words if any(g["kind"] != "mark" for g in w)]


def _small_caps_case(text: str, glyphs: list[dict]) -> str | None:
    """`text` (a capitals reading of a small-caps line) in the case the
    ink prints: a letter is upper case where the page has a full
    capital, lower case where it has a small one ("SHEM-TOV" over the ink
    of "Shem-Tov" is "Shem-Tov"). The reading's words are matched to the
    ink's words left to right; a reading word with no letter or digit (a
    lone hyphen) has no ink word. Returns None when the words cannot be
    matched one to one."""
    ink = iter(_ink_words(glyphs))
    read = text.split()
    if len(_ink_words(glyphs)) != sum(1 for w in read if any(c.isalnum() for c in w)):
        return None
    out = []
    for word in read:
        if not any(c.isalnum() for c in word):
            out.append(word)  # a lone hyphen or dash: ink kept no word for it
            continue
        letters = [g for g in next(ink) if g["kind"] != "mark"]
        chars, k = [], 0
        for c in word:
            if c.isalpha():
                kind = letters[k]["kind"] if k < len(letters) else "small"
                chars.append(c.upper() if kind == "cap" else c.lower())
                k += 1
            else:
                chars.append(c)
                k += c.isdigit()  # a digit is a glyph; punctuation is a mark
        out.append("".join(chars))
    return " ".join(out)


def _read_printed_line(page, box, hebrew: bool, agreement: float,
                       second: str = "", whole: bool = False) -> str | None:
    """See below; credit lines (`whole`) are read with ruled frames
    whited out, the title as it always was."""
    return _read_printed(page, box, hebrew, agreement, second, whole)


def _read_printed(page, box, hebrew: bool, agreement: float,
                  second: str, whole: bool) -> str | None:
    """A line read as `_read_line` reads it, in the case the ink prints
    it. A small-caps line is read from a copy with the small capitals
    scaled to full ones, and then put back in the case its ink shows
    ("A Tribute to Shem-Tov Levy"); a line truly printed in capitals
    ("ABBA GOLD") has no small capitals and stays as read. The small-caps
    path needs both the ink (two letter heights, nothing below the line)
    and the reading (all capitals once the heights are evened) to agree."""
    glyphs = [] if hebrew else _glyphs(page, box)
    if glyphs and _small_caps_ink(glyphs):
        image, new_box = _as_full_caps(page, box, glyphs)
        read = _read_line(image, new_box, agreement, glyphs=glyphs, plain=True,
                          whole=whole)
        letters = [c for c in (read or "") if c.isalpha()]
        if read and sum(c.isupper() for c in letters) >= 0.9 * len(letters):
            cased = _small_caps_case(read, glyphs)
            if cased:
                return cased
    # the title is read as it always was; the ink checks are for the
    # smaller credit lines, where a misread is as sure as the truth
    read = _read_line(page, box, agreement, hebrew=hebrew, second=second,
                      glyphs=(glyphs or None) if whole else None, whole=whole, rules=whole)
    if read and whole and glyphs and _capitals_ink(glyphs) and _case_flips(read):
        read = read.upper()  # "cAAlcAro" where the page prints CAALCARO
    return read


# --------------------------------------------------------------------------- #
# What a line is.
# --------------------------------------------------------------------------- #

_RIGHTS_RE = re.compile(r"©|\bcopyrights?\b|all rights reserved|\(c\)\s*\d{4}", re.IGNORECASE)
_ARRANGER_RE = re.compile(
    r"^\s*(?:(?:arrangement|arranged|arr\.?|tran[a-z]?[a-z]ribed|transcription|orchestrated|orch\.)"
    r"(?:\s+for\s+[^:]*?\s+by\b|\s+by\b)?\s*[:.\-]?|עיבוד\s*[:\-])\s*", re.IGNORECASE)
_LYRICIST_RE = re.compile(
    r"^\s*(?:(?:words|lyrics|text)\s+by\b|מילים\s*[:\-])\s*", re.IGNORECASE)
_COMPOSER_RE = re.compile(
    r"^\s*(?:(?:words\s+and\s+)?music\s+by\b|composed\s+by\b|by\b|לחן\s*[:\-])\s*",
    re.IGNORECASE)
_MONTHS = ("jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|"
           "april|june|july|august|september|october|november|december|"
           "ינואר|פברואר|מרץ|אפריל|מאי|יוני|יולי|אוגוסט|ספטמבר|אוקטובר|נובמבר|דצמבר")
_DATE_RE = re.compile(
    rf"^\s*(?:(?:{_MONTHS})\.?,?\s*\d{{0,2}},?\s*(?:19|20)\d\d"
    r"|\d{1,2}[./-]\d{1,2}[./-](?:19|20)?\d\d)\s*$", re.IGNORECASE)
# Instrument words: a left-hand header line holding one is the part label.
_INSTRUMENTS = re.compile(
    r"piano|keyboard|organ|synth|guitar|bass|drum|percussion|perc\.|timpani|mallet|"
    r"marimba|vibraphone|xylophone|glockenspiel|bells|flute|piccolo|oboe|clarinet|"
    r"bassoon|sax|horn|trumpet|cornet|flugel|trombone|euphonium|baritone|tuba|violin|"
    r"viola|cello|harp|voice|vocal|singer|soprano|alto|tenor|choir|score|conductor|"
    r"פסנתר|תופים|כלי הקשה|חליל|קלרינט|סקסופון|חצוצרה|טרומבון|קול|שירה",
    re.IGNORECASE)
_TEMPO_VOCAB = ("allegro", "moderato", "andante", "adagio", "lento", "vivo",
                "vivace", "presto", "largo", "grave", "tempo", "rubato", "swing",
                "ballad", "rock", "funk", "latin", "moderately", "slowly", "fast", "slow")
# A header line this close to the part name is the part label.
PART_NAME_LIKE = 0.7


def _is_tempo_words(line: str) -> bool:
    """True when most words are (possibly misread) tempo vocabulary."""
    def near(word, target):
        word = word.lower()
        if word == target:
            return True
        return len(word) == len(target) and sum(1 for a, b in zip(word, target) if a != b) <= 1

    words = _WORD_RE.findall(line)
    hits = sum(1 for w in words if any(near(w, t) for t in _TEMPO_VOCAB))
    return bool(words) and hits >= (len(words) + 1) // 2


def _side(box, width: int) -> str:
    """Where a line stands across the page: centre (its middle within a
    tenth of the page width of the page's middle), right or left."""
    x0, _, x1, _ = box
    if abs((x0 + x1) / 2 - width / 2) <= width * 0.1:
        return "center"
    return "right" if (x0 + x1) / 2 > width / 2 else "left"


def _quoted(text: str) -> bool:
    """A line in quotation marks: the song's own name inside a medley."""
    return bool(re.match(r"^\s*[\"“”„«']", text)
                or re.search(r"[\"“”»]\s*$", text))


def _person(text: str, prefix: re.Pattern) -> str:
    """The name in a credit line, its "Arr. -" or "by" taken off."""
    name = prefix.sub("", text, count=1)
    return name.strip(" -:.\u2013\u2014\"'") or ""


def _classify(text: str, side: str, part_names: list[str]) -> str | None:
    """The kind of a header line from its words and where it stands, or
    None when it is none of the kinds a header holds."""
    if _RIGHTS_RE.search(text):
        return "rights"
    for kind, pattern in (("arranger", _ARRANGER_RE), ("lyricist", _LYRICIST_RE),
                          ("composer", _COMPOSER_RE)):
        if pattern.match(text):
            return kind
    if _DATE_RE.match(text):
        return "date"
    if "=" in text or _is_tempo_words(text):
        return None
    # A part label stands on the left, or centred and short ("Basses");
    # an instrument named on the right over the first staff is a cue for
    # that staff ("W.W./Glockenspiel"), not the part.
    if side != "right" and any(_agree(text, n, PART_NAME_LIKE) for n in part_names if n):
        return "part name"
    if _INSTRUMENTS.search(text) and (side == "left"
                                      or (side == "center" and len(text.split()) <= 2)):
        return "part name"
    if _quoted(text):
        return "subtitle"
    return None


def _name_like(text: str) -> bool:
    """A person's name: two to four words, no digits, no slashes."""
    words = text.split()
    return (2 <= len(words) <= 4 and not re.search(r"[\d/=|@:;()_]", text)
            and all(sum(c.isalpha() for c in w) >= 2 or re.fullmatch(r"[A-Z]\.", w)
                    for w in words)
            and all(w[0].isupper() or "֐" <= w[0] <= "׿" for w in words))


# --------------------------------------------------------------------------- #
# The page's text.
# --------------------------------------------------------------------------- #

def read_page_text(page_png: Path, part_names: list[str] | None = None) -> list[PageLine]:
    """Every header and footer line of page 1 that reads with confidence
    and is one of the kinds a title block holds, in printed order.

    The header is everything above the first staff but the band just over
    it (tempo, character, instrument cues), except a quoted song name,
    which may stand right over the staff. The footer is what lies under
    the lowest ruled line; only its copyright lines are taken. Lines that
    are none of the kinds (a publisher's address, a recording note) are
    not written."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    page = Image.open(page_png).convert("L")
    part_names = part_names or []
    width = page.width
    first, il, last = _staff_rows(page)
    limit = first if first is not None else int(page.height * 0.16)
    cut = limit - HEADER_GAP_IL * il if first is not None else limit
    header = [line for line in _segment_lines(page.crop((0, 0, width, limit)))
              if _may_be_text(line["text"])
              and (line["box"][3] <= cut or _quoted(line["text"]))]
    footer = []
    if last is not None and last < page.height - 20:
        top = last + int(max(il, 10))
        footer = [line for line in _segment_lines(page.crop((0, top, width, page.height)), top)
                  if _wordy(line["text"]) and _RIGHTS_RE.search(line["text"])]

    # The title: the tallest centred line of the strip above the first
    # system, as tesseract's sparse pass finds it, read on its own. Lines
    # found here that are the title's own ink are dropped.
    found = _tallest_line(page.crop((0, 0, width, _header_bottom(page))))
    title_line = None
    if found:
        # read in English and English plus Hebrew, as the title always was
        title_line = {"box": found[1], "text": found[0], "hebrew": False}
        header = [l for l in header if _overlap(l["box"], title_line["box"]) < 0.3]
        header.insert(0, title_line)

    def read(line):
        is_title = line is title_line
        agreement = TITLE_AGREEMENT if is_title else LINE_AGREEMENT
        return _read_printed_line(page, line["box"], line["hebrew"], agreement,
                                  second="" if is_title else line["text"],
                                  whole=not is_title)

    lines = header + footer
    with ThreadPoolExecutor(max_workers=8) as pool:
        reads = list(pool.map(read, lines))

    out: list[PageLine] = []
    title_bottom = None
    for line, text in zip(lines, reads):
        # the side of a frame round a boxed line reads as a bar
        text = _FRAME_DEBRIS.sub("", text or "").strip()
        if not text or not _wordy(text) or _JUNK_CHARS.search(text):
            continue  # "_B_a_ss", "B> TRUMPET": a misread, not the print
        side = _side(line["box"], width)
        box = line["box"]
        if line is title_line:
            out.append(PageLine(text, box, "title", "center"))
            title_bottom = box[3]
            continue
        if line in footer:
            if _RIGHTS_RE.search(text):
                out.append(PageLine(text, box, "rights", side))
            continue
        kind = _classify(text, side, part_names)
        if kind is None and side == "center" and title_bottom is not None \
                and box[1] >= title_bottom:
            kind = "subtitle"  # a centred line under the title
        if kind == "subtitle":
            text = text.strip(" \"'\u201c\u201d\u201e\u00ab\u00bb")
        # an unclassed line may still be the name under a "transcribed by"
        out.append(PageLine(text, box, kind or "", side))
    _name_creators(out)
    title = next((l for l in out if l.kind == "title"), None)
    if title is not None and not any(l.kind == "composer" for l in out):
        # The top right-hand line beside or under the title, a bare name:
        # the composer, as title blocks print it ("Arturo Marquez" over
        # "transcribed by"). Not one above the title (a library stamp).
        right = [l for l in out if l.justify == "right" and l.kind in ("", "composer",
                                                                       "arranger", "lyricist", "date")
                 and l.box[1] >= title.box[1]]
        if right and right[0].kind == "" and _name_like(right[0].text):
            right[0].kind, right[0].name = "composer", right[0].text
    return [line for line in out if line.kind]


# Characters no header line prints; a reading holding one is a misread.
_JUNK_CHARS = re.compile(r"[_|\[\]{}<>~\\^`]")
_FRAME_DEBRIS = re.compile(r"^[|\[\]{}_~\s]+|[|\[\]{}_~\s]+$")


def _name_creators(lines: list[PageLine]) -> None:
    """Fill each creator line's `name`. A "transcribed by" alone on its
    line takes its name from the name printed right under it on the same
    side, which then joins the credit and is no line of its own."""
    prefixes = {"arranger": _ARRANGER_RE, "lyricist": _LYRICIST_RE,
                "composer": _COMPOSER_RE}
    for line in list(lines):
        if line.kind not in prefixes or line not in lines:
            continue
        line.name = _person(line.text, prefixes[line.kind])
        if line.name:
            continue
        height = line.box[3] - line.box[1]
        under = [l for l in lines if l.kind == "" and l.justify == line.justify
                 and _name_like(l.text) and 0 <= l.box[1] - line.box[3] <= 1.5 * height]
        if under:
            nxt = under[0]
            line.name = nxt.text
            line.text = f"{line.text} {nxt.text}"
            line.box = (min(line.box[0], nxt.box[0]), line.box[1],
                        max(line.box[2], nxt.box[2]), nxt.box[3])
            lines.remove(nxt)
        else:
            line.kind = ""  # "arranged by" with no name read: nothing to credit


# --------------------------------------------------------------------------- #
# Writing it.
# --------------------------------------------------------------------------- #

_CREATOR_KINDS = ("composer", "arranger", "lyricist")


def apply_page_text(result_path: Path, lines: list[PageLine],
                    page_size: tuple[int, int]) -> int:
    """Write the page's text into the file: the printed title as
    `work-title`, composer/arranger/lyricist as `identification`
    creators, copyright lines as `rights`, and every line as a page-1
    `<credit>` with its `credit-type`, placed and justified where the
    page prints it (positions scaled from the page image to the file's
    page layout). A subtitle is a credit only: OSMD draws movement-title
    as a second title. Returns credits written."""
    if not lines:
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    layout = root.find("defaults/page-layout")
    if layout is None:
        return 0  # no geometry to place a header with
    height = float(layout.findtext("page-height"))
    width = float(layout.findtext("page-width"))
    mm = root.findtext("defaults/scaling/millimeters")
    tenths = root.findtext("defaults/scaling/tenths")
    mm_per_tenth = float(mm) / float(tenths) if mm and tenths else 0.17
    px_w, px_h = page_size
    sx, sy = width / px_w, height / px_h

    title = next((l for l in lines if l.kind == "title"), None)
    if title is not None:
        work = root.find("work")
        if work is None:
            work = ET.Element("work")
            root.insert(0, work)
        work_title = work.find("work-title")
        if work_title is None:
            work_title = ET.SubElement(work, "work-title")
        work_title.text = title.text
    # MuseScore renders movement-title as a page header IN ADDITION to the
    # credits, and OSMD draws it as a second title.
    for mt in root.findall("movement-title"):
        root.remove(mt)

    identification = root.find("identification")
    if identification is None:
        identification = ET.Element("identification")
        after = [i for i, el in enumerate(root) if el.tag in ("work", "movement-number")]
        root.insert(after[-1] + 1 if after else 0, identification)
    existing = {(c.get("type"), _key(c.text or "")) for c in identification.findall("creator")}
    new_creators, new_rights = [], []
    for line in lines:
        if line.kind in _CREATOR_KINDS and line.name \
                and (line.kind, _key(line.name)) not in existing:
            creator = ET.Element("creator", type=line.kind)
            creator.text = line.name
            new_creators.append(creator)
            existing.add((line.kind, _key(line.name)))
        elif line.kind == "rights":
            # one field, a line per printed line: of several `rights`
            # MuseScore prints only the last
            if new_rights:
                new_rights[0].text += "\n" + line.text
            else:
                rights = ET.Element("rights")
                rights.text = line.text
                new_rights.append(rights)
    # The engine files every line it finds at a page's foot as `rights`:
    # page numbers ("- 5 -"), the publisher's address. Only a line that
    # reads as a copyright notice stays, and none once the page's own
    # notice was read here.
    for old in identification.findall("rights"):
        if new_rights or not _RIGHTS_RE.search(old.text or ""):
            identification.remove(old)
    # MusicXML order: creator*, rights*, encoding, ...
    children = list(identification)
    at = len([c for c in children if c.tag == "creator"])
    for el in new_creators:
        identification.insert(at, el)
        at += 1
    at = len([c for c in list(identification) if c.tag in ("creator", "rights")])
    for el in new_rights:
        identification.insert(at, el)
        at += 1

    part_list = root.find("part-list")
    at = list(root).index(part_list)
    added = 0
    # Lines printed one under the other on the same side go into one credit,
    # each with its own type: a renderer gives every side one text block, and
    # draws two separate credits there on top of each other.
    blocks: list[list] = []
    for line in sorted(lines, key=lambda l: (l.justify, l.box[1])):
        last = blocks[-1][-1] if blocks else None
        if (last is not None and line.kind != "title" and last.kind != "title"
                and last.justify == line.justify
                and line.box[1] - last.box[3] < 2 * (last.box[3] - last.box[1])):
            blocks[-1].append(line)
        else:
            blocks.append([line])
    blocks.sort(key=lambda b: min(lines.index(l) for l in b))
    for block in blocks:
        if len(block) > 1 and all(line.kind == "rights" for line in block):
            # the copyright lines as one text: MuseScore takes a rights
            # credit for its footer, and drew a second line of it again
            x0, y0 = min(l.box[0] for l in block), block[0].box[1]
            x1, y1 = max(l.box[2] for l in block), block[0].box[3]
            block = [PageLine("\n".join(l.text for l in block), (x0, y0, x1, y1),
                              "rights", block[0].justify)]
        credit = ET.Element("credit", page="1")
        for line in block:
            ET.SubElement(credit, "credit-type").text = line.kind
        for n, line in enumerate(block):
            x0, y0, x1, y1 = line.box
            x = {"left": x0, "center": (x0 + x1) / 2, "right": x1}[line.justify] * sx
            y = height - y0 * sy
            points = (y1 - y0) * sy * mm_per_tenth / 0.3528 / 0.72
            # no wider than it is printed: a boxed label's height is its
            # frame's, and at that size it ran into the title beside it
            wide = (x1 - x0) * sx * mm_per_tenth / 0.3528 / (0.42 * max(max(map(len, line.text.split("\n"))), 1))
            size = ("22" if line.kind == "title"
                    else f"{max(6, min(18, round(points), round(wide)))}")
            words = ET.SubElement(
                credit, "credit-words",
                {"default-x": f"{x:.0f}", "default-y": f"{y:.0f}",
                 "justify": line.justify, "halign": line.justify, "valign": "top",
                 "font-size": size})
            words.text = ("\n" if n else "") + line.text
            added += 1
        root.insert(at, credit)
        at += 1
    tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return added


def _png_bytes(image) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


# Two readings of one header line agree when their letters and digits
# match this closely (difflib ratio): "Wilhelm Miiller" against
# "Wilhelm Mi'lller" is 0.93, "559. 2018" against "Sep. 2013" 0.43.
CREDIT_AGREEMENT = 0.75


def _key(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def _agree(a: str, b: str, at_least: float) -> bool:
    from difflib import SequenceMatcher

    a, b = _key(a), _key(b)
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() >= at_least
def _sentence_boxes(omr_path: Path) -> dict[str, tuple[int, int, int, int]]:
    """{text: (x0, y0, x1, y1)} of every sentence on the first sheet of the
    Audiveris project: where the engine read each of its credits."""
    import zipfile

    out = {}
    with zipfile.ZipFile(omr_path) as z:
        names = sorted((n for n in z.namelist() if re.fullmatch(r"sheet#\d+/sheet#\d+\.xml", n)),
                       key=lambda n: int(n.split("#")[1].split("/")[0]))
        if not names:
            return out
        root = ET.fromstring(z.read(names[0]).decode("utf-8", "replace"))
    words = []
    for w in root.iter("word"):
        b = w.find("bounds")
        if b is not None and (w.get("value") or "").strip():
            x, y, ww, hh = (float(b.get(k)) for k in ("x", "y", "w", "h"))
            words.append((x, y, ww, hh, w.get("value").strip()))
    for sentence in root.iter("sentence"):
        b = sentence.find("bounds")
        if b is None:
            continue
        x, y, w, h = (float(b.get(k)) for k in ("x", "y", "w", "h"))
        inside = sorted((wx, v) for wx, wy, ww, wh, v in words
                        if x - 2 <= wx + ww / 2 <= x + w + 2 and y - 2 <= wy + wh / 2 <= y + h + 2)
        if inside:
            text = " ".join(" ".join(v for _, v in inside).split())
            out.setdefault(text, (int(x), int(y), int(x + w), int(y + h)))
    return out


def verify_engine_credits(page_png: Path, result_path: Path,
                          omr_path: Path | None) -> int:
    """Audiveris's own credits on page 1 checked against a second reading
    of their ink. Its legacy OCR prints a hand-style header as garble
    ("Aw. - 2m IleAuz" for "Arr. - Rafi Krauz"), and an unreadable line
    is worse than none: a credit stays only when the line read on its own
    (`_read_line`) says the same. A line read the same by both is kept as
    the engine wrote it; one the second reader cannot read, or reads
    otherwise, goes. Credits that are not on the first sheet, that junk
    tidying would drop anyway, or whose ink cannot be found are left as
    they are. Returns credits removed."""
    from PIL import Image

    try:
        from app.postprocess import _credit_junk
    except ImportError:  # run from local_bench
        from postprocess import _credit_junk

    if omr_path is None or not omr_path.exists():
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    boxes = _sentence_boxes(omr_path)
    page = None
    removed = 0
    for credit in root.findall("credit"):
        if (credit.get("page") or "1") != "1":
            continue
        words = credit.findall("credit-words")
        if not words or any(w.get("justify") for w in words):
            continue  # ours (apply_page_text), read with the vote already
        text = " ".join(" ".join(w.text or "" for w in words).split())
        if not text or _credit_junk(text) or text not in boxes:
            continue
        if page is None:
            page = Image.open(page_png).convert("L")
        read = _read_line(page, boxes[text])
        if read is None or not _agree(read, text, CREDIT_AGREEMENT):
            root.remove(credit)
            removed += 1
            # the same line as a creator would be drawn in the title block
            for parent in root.iter("identification"):
                for creator in list(parent.findall("creator")):
                    if _key(creator.text or "") == _key(text):
                        parent.remove(creator)
    if removed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return removed


def fix(page_png: Path, result_path: Path) -> list[str]:
    """Check the engine's credits against the page, then write the header
    and copyright lines read here (see `read_page_text`), all but a part
    label the file's part names already carry. Without a
    confident title no title is written and the work title from the file
    name stands. Returns the lines written, as "kind: text"."""
    from PIL import Image

    omr = next(iter(sorted(page_png.parent.glob("*.omr"))), None)
    verify_engine_credits(page_png, result_path, omr)
    root = ET.parse(result_path).getroot()
    part_names = [n.text or "" for n in root.iter("part-name")]
    lines = read_page_text(page_png, part_names)
    for line in lines:
        if line.kind == "title":
            line.text = _accents_from(line.text, root.findtext("work/work-title") or "")
    # a printed part label the file already names is not written again
    # (nor its misreading: "Clarinet 11" for "Clarinet II")
    lines = [l for l in lines if l.kind != "part name"
             or not any(_agree(l.text, n, PART_NAME_LIKE) for n in part_names if n)]
    if lines:
        settle_engine_credits(result_path, lines,
                              _sentence_boxes(omr) if omr is not None and omr.exists() else {})
    with Image.open(page_png) as page:
        size = page.size
    if apply_page_text(result_path, lines, size):
        return [f"{line.kind}: {line.text}" for line in lines]
    return []


def _accents_from(text: str, name: str) -> str:
    """`text` with the accents the file name gives a word that is spelled
    the same but for them, in the reading's own case: tesseract drops an
    accent ("Danzon", "MONTES") the uploader's file name kept ("Danzón",
    "Montés")."""
    import unicodedata

    def bare(word):
        return "".join(c for c in unicodedata.normalize("NFD", word)
                       if not unicodedata.combining(c)).lower()

    spelled = {bare(w): unicodedata.normalize("NFC", w)
               for w in re.findall(r"[^\W\d_]+", name)}

    def accent(m):
        word = m.group()
        source = spelled.get(bare(word))
        if source is None or len(source) != len(word) or bare(word) != word.lower():
            return word  # no such word in the name, or the reading has accents of its own
        return "".join(f.upper() if c.isupper() else f.lower() for c, f in zip(word, source))

    return re.sub(r"[^\W\d_]+", accent, text)


# An engine credit is the same printed line as one read here when their
# boxes overlap by this share of the smaller one, or (no box) their texts
# agree this closely: "arr. R011 Sebregts" against "arr. Ron Sebregts".
SAME_LINE_OVERLAP = 0.5
SAME_LINE_TEXT = 0.6


def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / max(smaller, 1)


def settle_engine_credits(result_path: Path, lines: list[PageLine],
                          boxes: dict[str, tuple[int, int, int, int]]) -> int:
    """The engine's own page-1 credits against the lines read here. One
    that is the same printed line as a line read here goes: ours replaces
    it, read by a vote and typed by its words. One the engine typed
    (composer, lyricist...) that is no line read here of that type keeps
    its text but loses the type: Audiveris types by position, so a staff
    label or a recording note comes out "composer", and the renderer
    would draw it as one. Creators that only repeat such a line go too.
    Returns credits changed."""
    tree = ET.parse(result_path)
    root = tree.getroot()
    changed = 0
    dropped = set()
    for credit in root.findall("credit"):
        if (credit.get("page") or "1") != "1":
            continue
        words = credit.findall("credit-words")
        if not words or any(w.get("justify") for w in words):
            continue  # ours
        text = " ".join(" ".join(w.text or "" for w in words).split())
        box = boxes.get(text)
        same = [l for l in lines
                if (box is not None and _overlap(box, l.box) >= SAME_LINE_OVERLAP)
                or _agree(text, l.text, SAME_LINE_TEXT)]
        kind = credit.find("credit-type")
        if same:
            root.remove(credit)
            dropped.add(_key(text))
            changed += 1
        elif kind is not None:
            credit.remove(kind)
            dropped.add(_key(text))
            changed += 1
    for identification in root.iter("identification"):
        for creator in list(identification.findall("creator")):
            if _key(creator.text or "") in dropped:
                identification.remove(creator)
    if changed:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return changed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    for line in fix(Path(sys.argv[1]), Path(sys.argv[2])):
        print(f"credit {line}")
