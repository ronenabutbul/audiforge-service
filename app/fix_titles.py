#!/usr/bin/env python
"""Recover the title block — including Hebrew — into the MusicXML.

Audiveris's legacy OCR garbles titles and CRASHES on right-to-left text, so
converted files lose the very words a musician recognizes the chart by.
LSTM Tesseract (eng+heb) reads the strip above the first system fine; each
recovered line becomes a <credit> on page 1, so MuseScore and the app show
the printed header. The filename-derived work-title stays as the piece name.

Used by convert.py; also runnable alone:
    .venv-homr/bin/python fix_titles.py <page_001.png> <result.musicxml>
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TESSERACT = os.environ.get("TESSERACT_BIN", "/opt/homebrew/bin/tesseract")
TESSDATA = Path(os.environ.get(
    "TESSDATA_DIR",
    Path(__file__).resolve().parent.parent / "local_bench" / "tools" / "tessdata"))

_WORD_RE = re.compile(r"[A-Za-z֐-׿]{2,}")
_SKIP_RE = re.compile(
    r"^(piano|flute|oboe|clarinet|trumpet|trombone|horn|voice|violin)\b",
    re.IGNORECASE)


def read_title_lines(page_png: Path) -> list[str]:
    """The header lines, title first; see read_header."""
    title, others = read_header(page_png)
    return ([title] if title else []) + others


def read_header(page_png: Path) -> tuple[str | None, list[str]]:
    """The title (None when it cannot be read with confidence) and up to
    five other header lines."""
    from PIL import Image

    page = Image.open(page_png).convert("L")
    # the header ends above the first staff and the words printed on it
    # (a tempo line, "Allegro", stands within a few interlines of it)
    bottom = _header_bottom(page)
    strip = page.crop((0, 0, page.width, bottom))
    # Block mode reads clean headers; sparse mode still gets the legible
    # words when print overlaps (some scans have colliding title lines);
    # the upscaled headline band rescues bold titles both modes fumble.
    headline = page.crop((0, int(page.height * 0.06), page.width,
                          int(page.height * 0.14)))
    headline = headline.resize((headline.width * 2, headline.height * 2),
                               Image.LANCZOS)
    raw_lines = []
    for image, psm in ((strip, "6"), (strip, "11"), (headline, "11")):
        proc = subprocess.run(
            [TESSERACT, "stdin", "stdout", "-l", "eng+heb", "--psm", psm],
            input=_png_bytes(image), capture_output=True, timeout=180,
            env={**os.environ, "TESSDATA_PREFIX": str(TESSDATA)},
        )
        raw_lines += proc.stdout.decode("utf-8", "replace").splitlines()
    lines = []
    for raw in raw_lines:
        line = re.sub(r"\s+", " ", raw).strip()
        words = _WORD_RE.findall(line)
        # Real header lines have at least two words or one long word, and
        # most of the line should be letters, not OCR noise.
        letters = sum(len(w) for w in words)
        if not words or letters < 5 or letters / max(len(line), 1) < 0.5:
            continue
        if _SKIP_RE.match(line):
            continue  # the part label; the file carries it already
        if "=" in line:
            continue  # tempo line; fix_tempo owns that
        if _is_tempo_words(line):
            continue  # "Allegro moderato" etc. — printed music, not header
        lines.append(line)
    # The title is the largest centred line at the top of the page. It is
    # read again on its own, as one line, which reads a display font far
    # better than the page-wide passes; when that read is confident it is
    # the title. When it is not, no title line is printed (the work title
    # from the file name stands) rather than a garbled one.
    title = None
    # only the header above the first staff: a staff's ink read as text
    # is taller than any title
    found = _tallest_line(strip)
    if found:
        tallest, box = found
        reread = _read_line(page, box)
        t_words = [w for w in _WORD_RE.findall(tallest) if len(w) >= 4]
        matches = [
            l for l in lines
            if any(_near_word(w, kw) for w in t_words
                   for kw in _WORD_RE.findall(l) if len(kw) >= 4)]
        lines = [l for l in lines if l not in matches]
        title = reread
    rest = [l for l in lines if l != title]
    deduped = _dedupe_best(rest)[:5]
    return title, [l for l in deduped if l != title][:5]


def _centred(box, page_width: int) -> bool:
    """A title is centred: its middle within a tenth of the page width of
    the page's middle (a part label or arranger line sits to one side)."""
    x0, _, x1, _ = box
    return abs((x0 + x1) / 2 - page_width / 2) <= page_width * 0.1


# The heights (pixels) a title line is scaled to before it is read, and
# the thickening (max-filter sizes) applied first: a display font reads
# differently at each, and the reads are put to a vote.
READ_HEIGHTS = (24, 32, 40, 48, 64)
READ_THICKEN = (1, 3, 5)
# A word of the title must win the vote with at least this share of the
# reads, or the line is not trusted.
TITLE_AGREEMENT = 0.3


def _read_line(page, box) -> str | None:
    """Read one printed line on its own (single-line mode). One read of a
    display font is unreliable, and tesseract's own confidence is too (it
    is often sure of a wrong letter), so the line is read at several
    heights and stroke weights, in English and English plus Hebrew, and
    each word goes to the reading most of them agree on. A read that mixes
    the two scripts is a misread and gets no vote. Returns None when a
    word wins too few of the reads to be trusted."""
    from collections import Counter

    from PIL import Image, ImageFilter

    x0, y0, x1, y1 = box
    pad = max(4, (y1 - y0) // 4)
    crop = page.crop((max(0, x0 - pad), max(0, y0 - pad),
                      min(page.width, x1 + pad), min(page.height, y1 + pad)))
    reads = []
    for height in READ_HEIGHTS:
        scale = height / max(1, y1 - y0)
        for size in READ_THICKEN:
            image = crop.filter(ImageFilter.MaxFilter(size)) if size > 1 else crop
            image = image.resize((max(1, int(image.width * scale)),
                                  max(1, int(image.height * scale))), Image.LANCZOS)
            for lang in ("eng", "eng+heb"):
                words = [w for w, _, _ in _tsv_words(image, lang, "7")]
                letters = [c for w in words for c in w if c.isalpha()]
                hebrew = any("\u0590" <= c <= "\u05ff" for c in letters)
                if words and not (hebrew and any(c.isascii() for c in letters)):
                    reads.append(words)
    if not reads:
        return None
    count = Counter(len(r) for r in reads).most_common(1)[0][0]
    reads = [r for r in reads if len(r) == count]
    # a whole read per vote; case aside, so "To" and "TO" agree
    title = []
    for i in range(count):
        votes = Counter(r[i].lower() for r in reads)
        word, n = votes.most_common(1)[0]
        if n < TITLE_AGREEMENT * len(reads) and len(word) > 1:
            return None
        forms = Counter(r[i] for r in reads if r[i].lower() == word)
        title.append(forms.most_common(1)[0][0])
    return " ".join(title) or None


# Words within this many interlines above the first staff are the
# staff's own (tempo, character), not the page header.
HEADER_GAP_IL = 2.5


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


def _tsv_words(image, lang: str, psm: str) -> list[tuple[str, float, tuple]]:
    """Tesseract's words with confidence and (page, block, par, line) key."""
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
    return [(w, c, k) for w, c, k, _ in words] if psm == "7" else words


def _line_score(line: str) -> float:
    """Cleanliness: mostly letters, no stray single chars, title-case words."""
    words = _WORD_RE.findall(line)
    letters = sum(len(w) for w in words)
    caps = sum(1 for w in words if w[0].isupper() and w[1:].islower())
    stray = len(re.findall(r"\b\w\b|[-–—:;.,]{2,}", line))
    return letters / max(len(line), 1) + 0.15 * caps - 0.3 * stray


def _near_word(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    if a in b or b in a:
        return True
    if len(a) == len(b) >= 5:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    return False


def _dedupe_best(lines: list[str]) -> list[str]:
    """Different OCR passes reread the same printed line with different
    mistakes. Cluster variants in printed order, keep the cleanest of each
    cluster, so the first cluster (the headline) stays first."""
    clusters: list[list[str]] = []
    for line in lines:
        words = [w for w in _WORD_RE.findall(line) if len(w) >= 4]
        home = next(
            (c for c in clusters
             if any(_near_word(w, kw) for w in words for k in c
                    for kw in _WORD_RE.findall(k) if len(kw) >= 4)),
            None)
        if home is None:
            clusters.append([line])
        else:
            home.append(line)
    return [max(c, key=_line_score) for c in clusters]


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


_TEMPO_VOCAB = ("allegro", "moderato", "andante", "adagio", "lento", "vivo",
                "vivace", "presto", "largo", "grave", "tempo", "rubato")


def _is_tempo_words(line: str) -> bool:
    """True when most words are (possibly misread) tempo vocabulary."""
    def near(word, target):
        word = word.lower()
        if word == target:
            return True
        if abs(len(word) - len(target)) > 1:
            return False
        return sum(1 for a, b in zip(word, target) if a != b) <= 1 \
            and len(word) == len(target)

    words = _WORD_RE.findall(line)
    hits = sum(1 for w in words if any(near(w, t) for t in _TEMPO_VOCAB))
    return bool(words) and hits >= (len(words) + 1) // 2


def _png_bytes(image) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def apply_titles(result_path: Path, lines: list[str], has_title: bool = True) -> int:
    """Insert the recovered lines as a POSITIONED page-1 header. Credit
    elements suppress MuseScore's synthesized title frame, so unpositioned
    credits would land as clutter at the page bottom — each line gets
    centered coordinates from the file's own page geometry instead."""
    if not lines:
        return 0
    tree = ET.parse(result_path)
    root = tree.getroot()
    layout = root.find("defaults/page-layout")
    if layout is None:
        return 0  # no geometry to place a header with; keep synthesized title
    height = float(layout.findtext("page-height"))
    width = float(layout.findtext("page-width"))
    # MuseScore maps credits onto its title/subtitle/composer frame slots,
    # so several mid-page lines pile into one slot. Emit at most three
    # credits: title, ONE merged subtitle, and a right-aligned credit for
    # "arranged by"-style lines.
    by_re = re.compile(r"\b(by|arr\.?|arranged|transcribed)\b", re.IGNORECASE)
    # Without a confident title no line is promoted to the title slot:
    # the work title from the file name stands instead.
    title = (re.sub(r"^[\W_]+|[\W_]+$", "", lines[0]) or lines[0]) if has_title else ""
    title_words = [w for w in _WORD_RE.findall(title) if len(w) >= 4]
    others, by_lines = [], []
    for line in lines[1 if has_title else 0:]:
        # A garbled re-read of the title must never reach the subtitle slot —
        # it renders on top of the clean title.
        if any(_near_word(w, kw) for w in title_words
               for kw in _WORD_RE.findall(line) if len(kw) >= 4):
            continue
        (by_lines if by_re.search(line) else others).append(line)
    slots = [(title, "center", width / 2, height - 45, "22")] if title else []
    if others:
        subtitle = " — ".join(others)
        if len(subtitle) > 90:  # credits don't wrap; a long merge overflows
            subtitle = subtitle[:87].rsplit(" ", 1)[0] + "…"
        slots.append((subtitle, "center", width / 2, height - 110, "12"))
    if by_lines:
        slots.append((" — ".join(by_lines), "right", width - 90,
                      height - 150, "11"))

    # MuseScore renders movement-title as a page header IN ADDITION to the
    # credits — with a credit header in place it doubles the title.
    for mt in root.findall("movement-title"):
        root.remove(mt)

    part_list = root.find("part-list")
    at = list(root).index(part_list)
    added = 0
    for text, align, x, y, size in slots:
        credit = ET.Element("credit", page="1")
        words = ET.SubElement(
            credit, "credit-words",
            {"default-x": f"{x:.0f}", "default-y": f"{y:.0f}",
             "justify": align, "halign": align, "valign": "top",
             "font-size": size})
        words.text = text
        root.insert(at, credit)
        at += 1
        added += 1
    if added:
        tree.write(result_path, encoding="UTF-8", xml_declaration=True)
    return added


# Two readings of one header line agree when their letters and digits
# match this closely (difflib ratio): "Wilhelm Miiller" against
# "Wilhelm Mi'lller" is 0.93, "559. 2018" against "Sep. 2013" 0.43.
CREDIT_AGREEMENT = 0.75
# A header line this close to the part name is the part label.
PART_NAME_LIKE = 0.7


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
            continue  # ours (apply_titles), read with the vote already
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
    """Check the engine's credits against the page, then add the header
    read here. Lines that are the part name (the file carries it) are
    not added. Without a confident title, no title line is added and the
    work title from the file name stands."""
    omr = next(iter(sorted(page_png.parent.glob("*.omr"))), None)
    verify_engine_credits(page_png, result_path, omr)
    title, others = read_header(page_png)
    part_names = [n.text or "" for n in ET.parse(result_path).getroot().iter("part-name")]
    others = [l for l in others
              if not any(_agree(l, n, PART_NAME_LIKE) for n in part_names if n)]
    lines = ([title] if title else []) + others
    if apply_titles(result_path, lines, has_title=title is not None):
        return lines
    return []


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    for line in fix(Path(sys.argv[1]), Path(sys.argv[2])):
        print(f"credit: {line}")
