"""Run Audiveris, keeping the .omr project file.

The remote audiveris service returns MusicXML only, but the livesheet
structure pass needs the .omr (stack geometry, staff lines, BINARY
images). The Mac bench (local_bench/run_bench.py) runs Audiveris through
this module too, with its own binary, so the service and the bench read a
PDF the same way: fail loudly when OCR was silently skipped (legacy
tessdata missing), fall back to page-by-page transcription when one bad
sheet makes Audiveris refuse to export the whole book, join every movement
it exports, and never register `heb` (Audiveris 5.11's WordScanner dies on
RTL and takes every TEXTS step with it).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

# Same logger as the service, so a movement join shows up in the job log
# next to everything else about that conversion.
logger = logging.getLogger("omr-service")

AUDIVERIS_BIN = os.environ.get("AUDIVERIS_BIN", "/opt/audiveris/bin/Audiveris")
# Audiveris needs the FULL legacy traineddata; the fix_* modules need the
# system tessdata instead (its configs/ directory drives TSV output), so the
# two paths are deliberately separate.
TESSDATA_DIR = os.environ.get(
    "AUDIVERIS_TESSDATA", "/usr/local/share/audiveris-tessdata")

# How long a whole book, and one page of the fallback, may take. The bench
# allows these and real charts need them: at the 600 s the service used to
# allow, a dense multi-page scan was cut off and the conversion went on
# with homr alone and no structure repair. Settable without a deploy,
# because the caller gives up on a job after its own ceiling.
BOOK_TIMEOUT_SECONDS = int(os.environ.get("AUDIVERIS_TIMEOUT_SECONDS", "1800"))
PAGE_TIMEOUT_SECONDS = int(os.environ.get("AUDIVERIS_PAGE_TIMEOUT_SECONDS", "900"))
# The same resolution homr's pages are rendered at.
RENDER_DPI = 300

# one JVM at a time — Audiveris is memory-hungry and jobs are short
_lock = threading.Lock()


class AudiverisUnavailable(RuntimeError):
    pass


class PageUnreadable(RuntimeError):
    """No page produced a readable multi-line staff."""

    def __init__(self, message: str, one_line: bool = False):
        super().__init__(message)
        self.one_line = one_line


def available() -> bool:
    return Path(AUDIVERIS_BIN).exists()


def _run(source: Path, output_dir: Path, timeout: int,
         binary: str | None = None, tessdata: str | None = None,
         constants: dict[str, str] | None = None) -> str:
    """One batch transcription of a PDF or a page image. Returns the
    combined log; raises subprocess.TimeoutExpired. `constants` are
    Audiveris settings for this run only."""
    env = {**os.environ, "TESSDATA_PREFIX": str(tessdata or TESSDATA_DIR)}
    settings = [arg for key, value in (constants or {}).items()
                for arg in ("-constant", f"{key}={value}")]
    with _lock:
        proc = subprocess.run(
            # -swap releases each sheet after its step, which keeps a
            # dense multi-page scan inside the container's memory. The
            # bench runs with it too now, so both sides start Audiveris
            # the same way; on the one part compared, the export with and
            # without it was the same file.
            [str(binary or AUDIVERIS_BIN), "-batch", "-export", "-swap", *settings,
             "-output", str(output_dir), str(source)],
            capture_output=True, text=True, timeout=timeout, env=env)
    return (proc.stdout or "") + (proc.stderr or "")


def _ocr_was_skipped(log: str, work_dir: Path) -> bool:
    """Legacy-mode tessdata missing or unusable: transcription continues
    but every text (titles, tempo words, rehearsal marks) is silently
    dropped. Audiveris says so on its console or in its own log file,
    depending on how it was started."""
    signs = ("Could not initialize TessBaseAPI", "Missing support for 'eng'")
    texts = [log] + [f.read_text(errors="replace") for f in work_dir.glob("*.log")]
    return any(sign in text for sign in signs for text in texts)


# --------------------------------------------------------------------------- #
# One-line percussion staves (bongos, a snare part on a single line)
# --------------------------------------------------------------------------- #
# Audiveris measures the staff spacing from the distance between staff
# lines. A page of one-line staves has no such distance: it takes the gap
# between two systems for it ("too high interline value of 239 pixels")
# and drops every sheet. It reads the page when told two things: that the
# staves have one line, and how large a staff space is.

_ONE_LINE_SIGNS = ("does not seem to contain multi-line staves", "too high interline")


def one_line_interline(omr: Path) -> float | None:
    """The size of a staff space on a page of one-line staves, read from
    the barlines: a barline of a one-line staff is four spaces tall and
    stands centred on the line. `omr` is the project of the failed run,
    which still holds each sheet's binary image. None when the page shows
    no such barlines."""
    import io

    import cv2
    import numpy as np
    from PIL import Image

    heights: list[int] = []
    with zipfile.ZipFile(omr) as z:
        for name in sorted(n for n in z.namelist() if n.endswith("/BINARY.png")):
            ink = (np.asarray(Image.open(io.BytesIO(z.read(name))).convert("L")) < 128
                   ).astype(np.uint8)
            long_runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                         np.ones((1, ink.shape[1] // 6), np.uint8))
            rows = np.flatnonzero(long_runs.sum(axis=1) > ink.shape[1] // 3)
            lines = [int(r) for k, r in enumerate(rows) if k == 0 or r - rows[k - 1] > 3]
            upright = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
            n, _lab, stats, _c = cv2.connectedComponentsWithStats(upright)
            for i in range(1, n):
                _x, y, w, h, _a = stats[i]
                if w <= 8 and any(abs(y + h / 2 - line) <= 0.1 * h for line in lines):
                    heights.append(int(h))
    if len(heights) < 4:
        return None
    return float(np.median(heights)) / 4


def widen_one_line_staves(omr: Path) -> int:
    """Rewrite every one-line staff of the project as a five-line staff
    whose middle line is the printed one. Everything that reads a project
    after Audiveris (the kind detector, the drum reader, the structure
    marks) looks for five-line staves and takes the staff's size from
    them; this is the one place that knows the staff has one line.
    Returns staves rewritten."""
    def five(match, il):
        body = match.group(2)
        line = re.search(r"<line\b.*?</line>", body, re.S).group(0)
        lines = "".join(
            re.sub(r'y="([\d.]+)"',
                   lambda g, k=k: f'y="{float(g.group(1)) + k * il:.1f}"', line)
            for k in (-2, -1, 0, 1, 2))
        body = re.sub(r"<lines>.*?</lines>", f"<lines>{lines}</lines>", body, flags=re.S)
        return f"<staff{match.group(1)}>{body}</staff>"

    rewritten = 0
    tmp = omr.with_suffix(".omr.tmp")
    with zipfile.ZipFile(omr) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if re.fullmatch(r"sheet#\d+/sheet#\d+\.xml", item.filename):
                text = data.decode("utf-8")
                scale = re.search(r'<interline\b[^>]*\bmain="([\d.]+)"', text)
                if scale:
                    il = float(scale.group(1))
                    text, n = re.subn(r"<one-line-staff([^>]*)>(.*?)</one-line-staff>",
                                      lambda m: five(m, il), text, flags=re.S)
                    rewritten += n
                    data = text.encode("utf-8")
            dst.writestr(item, data)
    tmp.replace(omr)
    return rewritten


def _run_one_line(pdf: Path, work: Path, timeout: int,
                  binary: str | None, tessdata: str | None) -> str | None:
    """Second run for a page of one-line staves. Returns its log, or None
    when the failed run's project shows no one-line barlines to measure."""
    failed = next((p for p in sorted(work.rglob("*.omr"))
                   if (work / "paged") not in p.parents), None)
    if failed is None:
        return None
    interline = one_line_interline(failed)
    if not interline:
        return None
    failed.unlink()
    logger.info("audiveris: one-line staves, staff space %.0f px", interline)
    log = _run(pdf, work, timeout, binary, tessdata, constants={
        "org.audiveris.omr.sheet.ProcessingSwitches.oneLineStaves": "true",
        "org.audiveris.omr.sheet.Scale.defaultInterlineSpecification": str(round(interline)),
    })
    for project in work.rglob("*.omr"):
        if (work / "paged") not in project.parents:
            widen_one_line_staves(project)
    return log


def transcribe(pdf: Path, work_dir: Path, timeout: int = 600) -> Path:
    """Run batch transcription; return the .omr path."""
    if not available():
        raise AudiverisUnavailable(f"no Audiveris binary at {AUDIVERIS_BIN}")
    log = _run(pdf, work_dir, timeout)
    omr = next(work_dir.rglob("*.omr"), None)
    if omr is None:
        one_line = ("does not seem to contain multi-line staves" in log
                    or "too high interline" in log)
        raise PageUnreadable(
            "Audiveris could not read any page", one_line=one_line)
    if "Could not initialize TessBaseAPI" in log:
        # legacy-mode tessdata missing: transcription continues but every
        # text (titles, tempo words) is silently dropped — refuse quietly
        # degraded results, same guard as the local bench
        raise AudiverisUnavailable(
            "tesseract legacy traineddata missing — OCR skipped")
    return omr


def _movement_ordinal(mxl: Path) -> tuple[int, str]:
    """Sort key for "<score>.mvt3.mxl". rglob order is filesystem order, so
    without this the movements arrive shuffled."""
    match = re.search(r"\.mvt(\d+)\.mxl$", mxl.name, re.IGNORECASE)
    return (int(match.group(1)) if match else 0, mxl.name)


def _measures_of(mxl: Path):
    """(root, part elements) of the score inside an .mxl container."""
    with zipfile.ZipFile(mxl) as z:
        names = [n for n in z.namelist()
                 if n.endswith(".xml") and not n.startswith("META-INF")]
        if not names:
            return None, []
        root = ET.fromstring(z.read(names[0]))
    return root, root.findall("part")


def _seam_overlap(tail, head, limit: int = 32) -> int:
    """Bars at the start of `head` that repeat the end of `tail`.

    Audiveris can restart a movement a few bars before the previous one
    ended, so joining them blind would print those bars twice. Compared on
    written pitch, which is what `postprocess.measure_signature` reads.
    """
    from app.postprocess import measure_signature

    tail_sigs = [measure_signature(m) for m in tail[-limit:]]
    head_sigs = [measure_signature(m) for m in head[:limit]]
    # Longest suffix of tail that is also a prefix of head. A run of empty
    # signatures is rest bars, which repeat everywhere and prove nothing.
    for size in range(min(len(tail_sigs), len(head_sigs)), 0, -1):
        candidate = head_sigs[:size]
        if tail_sigs[-size:] == candidate and any(candidate):
            return size
    return 0


def _measure_duration(measure) -> int:
    """Sounding length of a measure, ignoring chord notes (which share the
    duration of the note they hang off)."""
    total = 0
    for note in measure.findall("note"):
        if note.find("chord") is not None:
            continue
        text = note.findtext("duration")
        if text and text.isdigit():
            total += int(text)
    return total


def _pad_parts_to_equal_length(parts) -> int:
    """Give every part the same number of measures, with whole-bar rests.

    Audiveris can export a movement whose staves disagree - one sheet of a
    two-staff chart comes back as [48, 46] - and a score whose parts are
    different lengths is not one a renderer can read. The reference is the
    longest part, and the missing bars go on the end, which is where a
    truncated staff loses them.
    """
    lengths = [len(part.findall("measure")) for part in parts]
    if not lengths or len(set(lengths)) == 1:
        return 0

    longest = max(lengths)
    reference = parts[lengths.index(longest)].findall("measure")
    added = 0
    for part in parts:
        measures = part.findall("measure")
        for index in range(len(measures), longest):
            duration = _measure_duration(reference[index])
            measure = ET.SubElement(part, "measure")
            note = ET.SubElement(measure, "note")
            ET.SubElement(note, "rest", measure="yes")
            if duration:
                ET.SubElement(note, "duration").text = str(duration)
            ET.SubElement(note, "voice").text = "1"
            added += 1
    return added


def _merge_movements(mxls: list[Path], dest: Path) -> Path | None:
    """Join every exported movement into one score at `dest`.

    Audiveris splits a score into "<name>.mvt1.mxl", ".mvt2.mxl" and so on
    wherever it decides a new movement begins - a tempo change is enough,
    so a band chart with an Andante and a Variation exports as two. Reading
    only the first (or whichever the filesystem happened to hand back)
    silently discarded the rest of the piece, and everything downstream
    that aligns against this file inherited the loss.
    """
    if not mxls:
        return None

    # Movements can disagree on how many staves Audiveris found (one sheet
    # of a "Drums + Timpani" chart reads as a single part, the rest as two).
    # Only movements with the same part count can be joined without leaving
    # the parts different lengths, so group by that and keep whichever
    # group carries the most music - never fewer bars than the single
    # movement this used to return.
    groups: dict[int, list[Path]] = {}
    for mxl in sorted(mxls, key=_movement_ordinal):
        _, parts = _measures_of(mxl)
        if parts:
            groups.setdefault(len(parts), []).append(mxl)
    if not groups:
        return None

    def group_bars(paths: list[Path]) -> int:
        return sum(len(parts[0].findall("measure"))
                   for parts in (_measures_of(p)[1] for p in paths) if parts)

    count, chosen = max(groups.items(), key=lambda kv: group_bars(kv[1]))
    dropped = [m for k, v in groups.items() if k != count for m in v]
    if dropped:
        logger.warning(
            "audiveris: %d movement(s) have a different part count and "
            "cannot be joined: %s", len(dropped),
            ", ".join(m.name for m in dropped))

    base_root, base_parts = _measures_of(chosen[0])
    if base_root is None or not base_parts:
        return None

    joined = 0
    for mxl in chosen[1:]:
        _, parts = _measures_of(mxl)
        # One skip for the whole movement, read off the first part. Deciding
        # it per part would let one staff drop bars another kept, and parts
        # of different lengths are not a score any renderer can read.
        skip = _seam_overlap(base_parts[0].findall("measure"),
                             parts[0].findall("measure"))
        if skip:
            logger.info("%s: dropping %d bar(s) repeated at the seam",
                        mxl.name, skip)
        for base_part, part in zip(base_parts, parts):
            for measure in part.findall("measure")[skip:]:
                base_part.append(measure)
        joined += 1

    padded = _pad_parts_to_equal_length(base_parts)
    if padded:
        logger.warning("audiveris: %d rest bar(s) added so the parts are the "
                       "same length; a staff was exported short", padded)

    for part in base_parts:
        for number, measure in enumerate(part.findall("measure"), start=1):
            measure.set("number", str(number))

    if joined:
        logger.info("audiveris: joined %d movement file(s) into one score",
                    joined + 1)
    ET.ElementTree(base_root).write(dest, encoding="UTF-8",
                                    xml_declaration=True)
    return dest


@dataclass
class Conversion:
    """What a run produced: the MusicXML, or why there is none."""

    path: Path | None = None
    failure: str | None = None
    # True when the book would not export whole and was read page by page.
    paged: bool = False
    pages_skipped: list[int] = field(default_factory=list)


def _join_pages(page_scores: list[Path], dest: Path) -> Path:
    """Append each page's measures to the first page's parts. Unlike
    movements, pages never overlap, so nothing is dropped at the seam: two
    bars that repeat across a page turn are two printed bars."""
    base_tree = ET.parse(page_scores[0])
    base_parts = base_tree.getroot().findall("part")
    for page in page_scores[1:]:
        for base_part, part in zip(base_parts, ET.parse(page).getroot().findall("part")):
            base_part.extend(part.findall("measure"))
    for part in base_parts:
        for number, measure in enumerate(part.findall("measure"), start=1):
            measure.set("number", str(number))
    base_tree.write(dest, encoding="UTF-8", xml_declaration=True)
    return dest


def _convert_paged(pdf: Path, dest: Path, work: Path, pages: list[Path] | None,
                   binary: str | None, tessdata: str | None) -> Conversion:
    """Transcribe page by page and join the pages that work. One sheet
    with no readable system ("No system found") makes Audiveris refuse to
    export the whole book, and the other pages are lost with it."""
    paged_dir = work / "paged"
    paged_dir.mkdir(exist_ok=True)
    if pages is None:
        from pdf2image import convert_from_path

        pages = []
        for i, image in enumerate(convert_from_path(str(pdf), dpi=RENDER_DPI), start=1):
            page = paged_dir / f"page_{i:03d}.png"
            image.save(page, "PNG")
            pages.append(page)

    outcome = Conversion(paged=True)
    page_scores: list[Path] = []
    for i, page in enumerate(pages, start=1):
        # Audiveris names its output after the image it was given.
        page_dir = paged_dir / f"{i:03d}"
        page_dir.mkdir(exist_ok=True)
        try:
            _run(page, page_dir, PAGE_TIMEOUT_SECONDS, binary, tessdata)
        except subprocess.TimeoutExpired:
            logger.warning("audiveris: page %d timed out", i)
        score = _merge_movements(sorted(page_dir.rglob("*.mxl")),
                                 paged_dir / f"page_{i:03d}.musicxml")
        # The structure repair reads the first project file it finds under
        # the job, and it must be the book's, which covers every sheet. A
        # page's own project describes one page of the score.
        for project in page_dir.rglob("*.omr"):
            project.unlink()
        if score is None:
            logger.warning("audiveris: page %d unreadable, skipped", i)
            outcome.pages_skipped.append(i)
            if i >= 3 and not page_scores:
                outcome.failure = "the first pages have no readable music"
                return outcome
            continue
        page_scores.append(score)
    if not page_scores:
        outcome.failure = "Audiveris could not read any page"
        return outcome
    outcome.path = _join_pages(page_scores, dest)
    return outcome


def convert(pdf: Path, dest: Path, timeout: int = BOOK_TIMEOUT_SECONDS, *,
            work: Path | None = None, pages: list[Path] | None = None,
            binary: str | None = None, tessdata: str | None = None) -> Conversion:
    """Transcribe `pdf` and write its MusicXML to `dest`, every movement
    joined. Audiveris' own files (the .omr project among them) land in
    `work`, by default a folder beside `dest`. `pages` are the PDF's pages
    already rendered at RENDER_DPI, for the page-by-page fallback; without
    them it renders its own. Never raises: a run that produced nothing
    says why in `failure`, so the caller can report it."""
    # A folder of its own holds nothing but what Audiveris wrote; one the
    # caller chose (the bench shares it with homr's pages) may not.
    own_folder = work is None
    work = work or dest.parent / "audiveris-work"
    work.mkdir(parents=True, exist_ok=True)
    if not Path(binary or AUDIVERIS_BIN).exists():
        return Conversion(failure=f"no Audiveris binary at {binary or AUDIVERIS_BIN}")
    try:
        log = _run(pdf, work, timeout, binary, tessdata)
    except subprocess.TimeoutExpired:
        return Conversion(failure=f"Audiveris timed out after {timeout} s")
    if _ocr_was_skipped(log, work):
        return Conversion(failure="Audiveris ran without OCR (tesseract legacy "
                                  "traineddata missing or unusable)")
    paged_dir = work / "paged"
    exported = [m for m in sorted(work.rglob("*.mxl")) if paged_dir not in m.parents]
    if not exported and own_folder:
        # An export written uncompressed, as the service has always accepted.
        loose = next((x for x in sorted(work.rglob("*.xml"))
                      if "META-INF" not in str(x)), None)
        if loose is not None:
            dest.write_bytes(loose.read_bytes())
            return Conversion(path=dest)
    if not exported and any(sign in log for sign in _ONE_LINE_SIGNS):
        try:
            again = _run_one_line(pdf, work, timeout, binary, tessdata)
        except subprocess.TimeoutExpired:
            return Conversion(failure=f"Audiveris timed out after {timeout} s")
        if again is not None:
            exported = [m for m in sorted(work.rglob("*.mxl")) if paged_dir not in m.parents]
            if not exported:
                return Conversion(failure="the page holds one-line staves Audiveris "
                                          "could not read")
    if not exported:
        outcome = _convert_paged(pdf, dest, work, pages, binary, tessdata)
        if outcome.path is None and "does not seem to contain multi-line staves" in log:
            outcome.failure = "the page does not contain multi-line staves"
        return outcome
    if _merge_movements(exported, dest) is None:
        return Conversion(failure="Audiveris exported no readable MusicXML")
    return Conversion(path=dest)


def convert_musicxml(pdf: Path, dest: Path,
                     timeout: int = BOOK_TIMEOUT_SECONDS) -> Path | None:
    """`convert`, for a caller that only wants the file. Returns None on
    failure (the fusion pipeline treats a missing Audiveris result as
    homr-only)."""
    return convert(pdf, dest, timeout).path
