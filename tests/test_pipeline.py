#!/usr/bin/env python
"""The service and the Mac bench convert a piece the same way.

Offline and quick: the cached engine outputs under `local_bench/results/`
stand in for homr and Audiveris, and the steps that read the page with
tesseract are left to `replay.py --check`, which is the slow, complete
version of `test_server_and_bench_agree_on_every_cached_piece`.

Run (from local_bench/, no pytest needed; pytest collects it too):
    .venv-homr/bin/python ../tests/test_pipeline.py
    .venv-homr/bin/python ../tests/test_pipeline.py forward     # by name
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmark"))

import replay  # noqa: E402

from app import audiveris_local, pipeline, postprocess  # noqa: E402

_SCRATCH = Path(tempfile.mkdtemp(prefix="omr-pipeline-tests-"))
RESULTS_CONVERT = REPO / "local_bench" / "results" / "convert"
_loaded: dict = {}


def scratch(name: str) -> Path:
    path = _SCRATCH / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def server():
    if "server" not in _loaded:
        _loaded["server"] = replay.load_server(REPO, scratch("jobs"))
    return _loaded["server"]


def bench():
    if "bench" not in _loaded:
        _loaded["bench"] = replay.load_bench(REPO)
    return _loaded["bench"]


def quiet(fn, *args, **kwargs):
    """Run with the pipelines' progress chatter kept off the test output."""
    import contextlib
    import io
    import logging

    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)
    finally:
        logging.disable(logging.NOTSET)


# --------------------------------------------------------------------------- #
# Small scores written by hand.
# --------------------------------------------------------------------------- #

def note(duration: int, step: str | None = "C", voice: int = 1, kind: str | None = None,
         x: int | None = None, chord: bool = False, whole_bar: bool = False) -> str:
    """One <note>: a pitch, or a rest when `step` is None."""
    body = "<chord/>" if chord else ""
    if step is None:
        body += '<rest measure="yes"/>' if whole_bar else "<rest/>"
    else:
        body += f"<pitch><step>{step}</step><octave>4</octave></pitch>"
    body += f"<duration>{duration}</duration><voice>{voice}</voice>"
    if kind:
        body += f"<type>{kind}</type>"
    at = f' default-x="{x}"' if x is not None else ""
    return f"<note{at}>{body}</note>"


def backup(duration: int) -> str:
    return f"<backup><duration>{duration}</duration></backup>"


def forward(duration: int, voice: int = 1) -> str:
    return f"<forward><duration>{duration}</duration><voice>{voice}</voice></forward>"


def homr_attributes(divisions: int, beats: int, beat_type: int) -> str:
    """The way homr opens a part: divisions in one <attributes>, the key,
    time signature and clef in a second one."""
    return (f"<attributes><divisions>{divisions}</divisions></attributes>"
            f"<attributes><key><fifths>0</fifths></key>"
            f"<time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
            f"<clef><sign>G</sign><line>2</line></clef></attributes>")


def one_attributes(divisions: int, beats: int, beat_type: int) -> str:
    return (f"<attributes><divisions>{divisions}</divisions>"
            f"<time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
            f"</attributes>")


def score(*parts: list[str]) -> str:
    """A score-partwise from, per part, a list of measure bodies."""
    listing = "".join(f'<score-part id="P{i}"><part-name>Voice</part-name></score-part>'
                      for i in range(1, len(parts) + 1))
    body = ""
    for i, measures in enumerate(parts, start=1):
        bars = "".join(f'<measure number="{n}">{m}</measure>'
                       for n, m in enumerate(measures, start=1))
        body += f'<part id="P{i}">{bars}</part>'
    return (f'<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f"<part-list>{listing}</part-list>{body}</score-partwise>")


def write(name: str, xml: str) -> Path:
    path = scratch("xml") / name
    path.write_text(xml)
    return path


def first_attributes_validity(path: Path) -> float:
    """The count the service used to make: only the first <attributes> of
    a measure was read. Kept here to show what the fix changes."""
    root = ET.parse(path).getroot()
    valid = total = 0
    for part in root.findall("part"):
        divisions, beats, beat_type = 1, 4, 4
        for measure in part.findall("measure"):
            attrs = measure.find("attributes")
            if attrs is not None:
                if (d := attrs.findtext("divisions")) is not None:
                    divisions = int(d)
                time = attrs.find("time")
                if time is not None:
                    beats = int(time.findtext("beats") or beats)
                    beat_type = int(time.findtext("beat-type") or beat_type)
            extent = pipeline.measure_extent(measure)
            total += 1
            valid += extent == 0 or extent == divisions * beats * 4 // beat_type
    return valid / max(total, 1)


def validity(path: Path) -> float:
    valid, total = pipeline.rhythm_validity(ET.parse(path).getroot())
    return valid / max(total, 1)


def prepared_homr(piece: str) -> Path:
    path = scratch("homr") / f"{piece}.musicxml"
    if not path.exists():
        shutil.copy(replay.cached_homr(piece), path)
        pipeline.prepare_homr(path)
    return path


def prepared_audiveris(piece: str) -> Path:
    path = scratch("aud") / f"{piece}.musicxml"
    if not path.exists():
        source = replay.audiveris_as_run(piece, audiveris_local, scratch("aud-joined"),
                                         joins=True, falls_back=True)
        shutil.copy(source, path)
        work = scratch("aud-work") / piece
        replay.stage(piece, work)
        pipeline.prepare_audiveris(path, work)
    return path


# --------------------------------------------------------------------------- #
# Reading the meter.
# --------------------------------------------------------------------------- #

def test_time_signature_is_read_from_a_second_attributes_block():
    """homr's bar 1: divisions in the first <attributes>, 3/4 in the second.
    Reading only the first scored every bar of the piece against 4/4."""
    bar = note(4) + note(4) + note(4)
    path = write("two_attributes.musicxml",
                 score([homr_attributes(4, 3, 4) + bar, bar, bar, bar]))
    assert first_attributes_validity(path) == 0.0, "the old reading saw 4/4"
    assert validity(path) == 1.0
    meters = [m for _, m in pipeline.measures_with_meter(
        ET.parse(path).getroot().find("part"))]
    assert all((m.divisions, m.beats, m.beat_type) == (4, 3, 4) for m in meters)
    assert meters[-1].bar == 12 and meters[-1].quarters == 3


def test_meter_carries_across_bars_and_starts_afresh_per_part():
    three_four = [one_attributes(2, 3, 4) + note(6), note(6),
                  one_attributes(2, 2, 4) + note(4), note(4)]
    # The second part declares divisions of its own and no time signature
    # until bar 2; it must not inherit the first part's 2/4 or divisions.
    second = ["<attributes><divisions>8</divisions></attributes>" + note(32),
              one_attributes(8, 6, 8) + note(24), note(24)]
    path = write("two_parts.musicxml", score(three_four, second))
    parts = ET.parse(path).getroot().findall("part")
    first = [m.bar for _, m in pipeline.measures_with_meter(parts[0])]
    other = [m.bar for _, m in pipeline.measures_with_meter(parts[1])]
    assert first == [6, 6, 4, 4], first
    assert other == [32, 24, 24], other
    report = pipeline.rhythm_report(path)
    assert report["underfull"] == [] and report["overfull"] == [], report


def test_six_eight_bars_count_as_full():
    six = note(1) * 6                                   # six eighths, divisions 2
    two_voices = note(3) + note(3) + backup(6) + note(6, "E", voice=2)
    path = write("six_eight.musicxml", score(
        [homr_attributes(2, 6, 8) + six, two_voices, six, note(1) * 5]))
    assert first_attributes_validity(path) == 0.0       # 6/8 measured as 4/4
    valid, total = pipeline.rhythm_validity(ET.parse(path).getroot())
    assert (valid, total) == (3, 4)
    assert pipeline.rhythm_report(path)["underfull"] == [4]


def test_cached_three_four_piece_is_no_longer_scored_against_four_four():
    """Beethoven Op. 18 no. 1, viola: 3/4, then 9/8, 3/4 and 2/4."""
    piece = "Beethoven Op18-1 - Viola (OSQ)"
    raw = scratch("raw") / "viola.musicxml"
    shutil.copy(replay.cached_homr(piece), raw)
    postprocess.normalize_homr(raw)
    assert first_attributes_validity(raw) < 0.15, "what the service used to see"
    assert validity(raw) > 0.85
    assert validity(prepared_homr(piece)) > 0.95, "silent bars now their bar's length"


def test_cached_six_eight_piece_reads_its_meter():
    merged = replay.RESULTS / "convert" / "Hallelujah - Percussion 1" / "merged.musicxml"
    if not merged.exists():
        return "skipped: no cached 6/8 piece"
    path = scratch("raw") / "hallelujah.musicxml"
    shutil.copy(merged, path)
    pipeline.prepare_homr(path)
    meters = {(m.beats, m.beat_type) for _, m in pipeline.measures_with_meter(
        ET.parse(path).getroot().find("part"))}
    assert meters == {(6, 8)}, meters
    assert validity(path) > first_attributes_validity(path)


# --------------------------------------------------------------------------- #
# Rests: whole bars, and nothing invented.
# --------------------------------------------------------------------------- #

def test_whole_bar_rest_is_as_long_as_its_bar():
    whole = note(16, None, kind="whole")                 # homr: four quarters
    path = write("whole_rests.musicxml", score([
        homr_attributes(4, 3, 4) + whole,                # 3/4
        whole,
        one_attributes(4, 2, 4) + whole,                 # 2/4
        one_attributes(4, 9, 8) + whole,                 # 9/8
        one_attributes(4, 4, 4) + whole,                 # 4/4: already right
        note(16, None, kind="whole") + backup(16) + note(16, "E", voice=2),
    ]))
    before = ET.parse(path).getroot().find("part").findall("measure")[4]
    untouched = ET.tostring(before)
    assert pipeline.settle_whole_bar_rests(path) == 4
    measures = ET.parse(path).getroot().find("part").findall("measure")
    assert [m.find("note").findtext("duration") for m in measures] == \
        ["12", "12", "8", "18", "16", "16"]
    assert all(m.find("note/rest").get("measure") == "yes" for m in measures[:4])
    assert ET.tostring(measures[4]) == untouched, "a right rest is left as written"
    assert measures[5].find("note/rest").get("measure") is None, \
        "a whole rest beside another voice is not the whole bar"
    assert validity(path) == 1.0
    assert pipeline.settle_whole_bar_rests(path) == 0, "nothing left to do"


def test_no_rest_is_ever_added_to_pad_a_bar():
    """The service used to append a rest to every short bar. It no longer
    changes the file at all, full bar or short."""
    assert not hasattr(server(), "_fix_rhythm")
    full = note(4) * 4
    short = note(4) * 3
    late_voice = note(8) + note(8) + backup(16) + forward(8, 2) + note(8, "E", voice=2)
    path = write("rhythm.musicxml", score(
        [homr_attributes(4, 4, 4) + full, short, late_voice, note(4) * 5, ""]))
    before = path.read_bytes()
    report = pipeline.rhythm_report(path)
    assert path.read_bytes() == before
    assert report == {"underfull": [2], "overfull": [4], "underfull_fixed": []}, report

    for piece in replay.cached_pieces():
        path = prepared_homr(piece)
        before = path.read_bytes()
        report = pipeline.rhythm_report(path)
        assert path.read_bytes() == before, piece
        assert report["underfull_fixed"] == [], piece


def test_finished_score_has_no_more_rests_than_its_steps_account_for():
    """End to end on a cached piece with no project file: every rest in
    the result was in homr's own output."""
    piece = "Adele - Trumpet 1"
    result, status = quiet(replay.replay_server, server(), piece,
                           scratch("server") / "no-pad", aud=None, project=False)
    rests = lambda p: sum(1 for n in ET.parse(p).getroot().iter("note")
                          if n.find("rest") is not None)
    assert rests(result) == rests(prepared_homr(piece))
    assert status["rhythm"]["underfull_fixed"] == []


# --------------------------------------------------------------------------- #
# Forwards and rests Audiveris saw and did not write.
# --------------------------------------------------------------------------- #

def project(bars: list[dict]) -> Path:
    """A one-sheet Audiveris project file holding just what
    `restore_printed_rests` reads. Each bar: {"left", "heads": [x...],
    "rests": [(x, shape)...]} in pixels; one interline is 20 px, so a
    tenth is 2 px."""
    def bounds(x: int, y: int) -> str:
        return f'<bounds x="{x}" y="{y}" w="20" h="20"/>'

    inters, measures, stacks = "", "", ""
    ident = 100
    for index, bar in enumerate(bars):
        heads, rests = [], []
        for x in bar["heads"]:
            ident += 1
            heads.append(str(ident))
            inters += f'<head-chord id="{ident}">{bounds(x, 50)}</head-chord>'
        for x, shape in bar["rests"]:
            ident += 2
            rests.append(str(ident))
            inters += (f'<rest id="{ident - 1}" shape="{shape}">{bounds(x, 60)}</rest>'
                       f'<rest-chord id="{ident}">{bounds(x, 60)}</rest-chord>')
        measures += (f'<measure id="{index + 1}"><head-chords>{" ".join(heads)}</head-chords>'
                     f'<rest-chords>{" ".join(rests)}</rest-chords></measure>')
        stacks += f'<stack id="{index + 1}" left="{bar["left"]}" right="{bar["left"] + 400}"/>'
    sheet = (f'<sheet><scale><interline min="19" main="20" max="21"/></scale><page id="1">'
             f'<system id="1">{stacks}<part id="1">{measures}</part>'
             f'<sig><inters>{inters}</inters></sig></system></page></sheet>')
    path = scratch("omr") / f"project-{len(list(scratch('omr').iterdir()))}.omr"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("sheet#1/sheet#1.xml", sheet)
    return path


def tokens(path: Path) -> list[list[str]]:
    return replay.measure_tokens(ET.parse(path).getroot())


def test_forward_in_the_only_voice_becomes_a_rest():
    path = write("forward_single.musicxml", score([
        one_attributes(4, 4, 4) + note(4) + forward(4) + note(8),
        note(4) + forward(6) + note(6),          # a dotted quarter of silence
    ]))
    counts = pipeline.restore_printed_rests(path, None)
    assert counts == {"rests_restored": 0, "forwards_named": 2}, counts
    assert tokens(path) == [["C4:1", "R:1", "C4:2"], ["C4:1", "R:3/2", "C4:3/2"]]
    root = ET.parse(path).getroot()
    assert next(root.iter("forward"), None) is None
    named = [n for n in root.iter("note") if n.find("rest") is not None]
    assert [n.findtext("type") for n in named] == ["quarter", "quarter"]
    assert len(named[1].findall("dot")) == 1


def test_forward_that_only_starts_a_second_voice_stays():
    """Two voices: the second enters on beat 2. Nothing is printed before
    its entry, so the gap stays a gap."""
    bar = (note(4) * 4 + backup(16) + forward(4, 2) + note(4, "E", voice=2))
    path = write("forward_second_voice.musicxml",
                 score([one_attributes(4, 4, 4) + bar]))
    before = path.read_bytes()
    counts = pipeline.restore_printed_rests(path, None)
    assert counts == {"rests_restored": 0, "forwards_named": 0}, counts
    assert path.read_bytes() == before


def test_second_voice_forward_becomes_a_rest_when_the_page_shows_one():
    """Same bar, but the project file holds a quarter rest glyph, not in
    the export, sitting before the second voice's note."""
    bar = (note(4, x=20) + note(4, x=60) + note(4, x=100) + note(4, x=140)
           + backup(16) + forward(4, 2) + note(4, "E", voice=2, x=60, chord=False))
    path = write("forward_glyph.musicxml", score([one_attributes(4, 4, 4) + bar]))
    # Heads at 20/60/100/140 and the second voice's at 60 (tenths) = 2 px each.
    omr = project([{"left": 1000, "heads": [1040, 1120, 1120, 1200, 1280],
                    "rests": [(1042, "QUARTER_REST")]}])
    counts = pipeline.restore_printed_rests(path, omr)
    assert counts == {"rests_restored": 0, "forwards_named": 1}, counts
    assert tokens(path)[0][-2:] == ["R:1", "E4:1"]
    rest = [n for n in ET.parse(path).getroot().iter("note") if n.find("rest") is not None][0]
    assert rest.findtext("voice") == "2" and rest.findtext("type") == "quarter"

    # A glyph of another length proves nothing about this gap.
    path = write("forward_glyph_other.musicxml", score([one_attributes(4, 4, 4) + bar]))
    omr = project([{"left": 1000, "heads": [1040, 1120, 1120, 1200, 1280],
                    "rests": [(1042, "EIGHTH_REST")]}])
    assert pipeline.restore_printed_rests(path, omr)["forwards_named"] == 0


def test_rest_audiveris_saw_and_dropped_goes_back_in_its_place():
    """A one-voice bar an eighth short, closed by a stray <backup>, and an
    eighth rest glyph between its second and third notes that the export
    left out - the shape of bar 15 of the cached flugelhorn part."""
    short = (note(3, x=15, kind="eighth") + note(1, x=56, kind="16th")
             + note(2, x=112, kind="eighth") + note(8, x=145, kind="half") + backup(14))
    full = note(4, x=15) + note(4, x=60) + note(4, x=105) + note(4, x=150)
    path = write("dropped_rest.musicxml",
                 score([one_attributes(4, 4, 4) + short, full]))
    omr = project([
        {"left": 1000, "heads": [1030, 1112, 1224, 1290], "rests": [(1156, "EIGHTH_REST")]},
        # A full bar with a spurious glyph: there is no time for it.
        {"left": 1400, "heads": [1430, 1520, 1610, 1700], "rests": [(1560, "QUARTER_REST")]},
    ])
    full_before = ET.tostring(ET.parse(path).getroot().find("part").findall("measure")[1])
    counts = pipeline.restore_printed_rests(path, omr)
    assert counts == {"rests_restored": 1, "forwards_named": 0}, counts
    measures = ET.parse(path).getroot().find("part").findall("measure")
    assert tokens(path)[0] == ["C4:3/4", "C4:1/4", "R:1/2", "C4:1/2", "C4:2"]
    assert measures[0].find("backup") is None, "the stray backup goes with the gap"
    assert pipeline.measure_extent(measures[0]) == 16
    assert ET.tostring(measures[1]) == full_before, "a full bar gets no rest"


def test_dropped_rest_is_not_restored_when_the_bar_cannot_be_identified():
    """Notes not where the project file has them: this may be another bar
    with the same number of notes, so the glyph is not trusted."""
    short = (note(3, x=15) + note(1, x=56) + note(2, x=112) + note(8, x=145) + backup(14))
    path = write("dropped_unsure.musicxml", score([one_attributes(4, 4, 4) + short]))
    omr = project([{"left": 1000, "heads": [1030, 1150, 1260, 1330],
                    "rests": [(1200, "EIGHTH_REST")]}])
    before = path.read_bytes()
    assert not any(pipeline.restore_printed_rests(path, omr).values())
    assert path.read_bytes() == before
    # And a glyph that is not the missing time (a quarter for an eighth).
    omr = project([{"left": 1000, "heads": [1030, 1112, 1224, 1290],
                    "rests": [(1156, "QUARTER_REST")]}])
    assert not any(pipeline.restore_printed_rests(path, omr).values())


def test_cached_exports_gain_only_rests_the_page_shows():
    """Flugelhorn 1, bar 15: the eighth rest after the dotted-eighth pair
    is on the page and in the project file, and was not in the export."""
    piece = "Abba Gold - Flugelhorn 1"
    raw = ET.parse(replay.cached_audiveris(piece)).getroot()
    bar = raw.find("part").findall("measure")[14]
    assert pipeline.measure_extent(bar) == 42, "short by an eighth (48 is full)"
    fixed = ET.parse(prepared_audiveris(piece)).getroot().find("part").findall("measure")[14]
    assert pipeline.measure_extent(fixed) == 48 and fixed.find("backup") is None
    assert [n.findtext("type") for n in fixed.findall("note")
            if n.find("rest") is not None] == ["eighth"]

    # The trombone's one forward opens a second voice (a divisi note on
    # beat 2 with nothing printed before it): it stays.
    piece = "Abba Gold - Trombone 1"
    count = lambda p: sum(1 for _ in ET.parse(p).getroot().iter("forward"))
    assert count(replay.cached_audiveris(piece)) == 1
    assert count(prepared_audiveris(piece)) == 1

    # Nothing is ever taken away or lengthened past the bar.
    for piece in replay.cached_pieces():
        raw = ET.parse(replay.audiveris_as_run(
            piece, audiveris_local, scratch("aud-joined"), True, True)).getroot()
        done = ET.parse(prepared_audiveris(piece)).getroot()
        sounding = lambda r: [n.findtext("pitch/step") for n in r.iter("note")
                              if n.find("rest") is None]
        assert sounding(raw) == sounding(done), piece
        if len(done.findall("part")) != 1:
            assert ET.tostring(raw) == ET.tostring(done), f"{piece}: a score is left alone"
            continue
        for (before, meter), after in zip(
                pipeline.measures_with_meter(raw.find("part")),
                done.find("part").findall("measure")):
            if ET.tostring(before) != ET.tostring(after):
                assert pipeline.measure_extent(after) <= meter.bar, piece


# --------------------------------------------------------------------------- #
# The engine choice.
# --------------------------------------------------------------------------- #

def old_bench_choice(homr: Path, aud: Path) -> str:
    """The rule `local_bench/convert.py` carried before it was shared,
    written out again so the shared one is checked against something
    other than itself."""
    import score as scorer

    def valid(path):
        good, total = scorer.rhythm_validity(ET.parse(path).getroot())
        return good / max(total, 1)

    def bars(path):
        return len(ET.parse(path).getroot().find("part").findall("measure"))

    def lyrics(path):
        return sum(1 for _ in ET.parse(path).getroot().iter("lyric"))

    most = max(bars(homr), bars(aud), 1)
    h_val = valid(homr) * bars(homr) / most
    a_val = valid(aud) * bars(aud) / most
    if lyrics(aud) >= 10 > lyrics(homr) and a_val >= h_val - 0.05:
        h_val = -1.0
    return "homr" if h_val >= a_val else "audiveris"


def test_shared_choice_is_the_bench_rule_on_every_cached_piece():
    import score as scorer

    chosen = {}
    for piece in replay.cached_pieces():
        homr, aud = prepared_homr(piece), prepared_audiveris(piece)
        choice = pipeline.select_engine(homr, aud)
        assert choice.base == old_bench_choice(homr, aud), piece
        chosen[piece] = choice.base
        # The service's image has no benchmark/score.py; its own count of
        # valid bars must be the bench scorer's.
        for path in (homr, aud):
            root = ET.parse(path).getroot()
            assert pipeline.rhythm_validity(root) == scorer.rhythm_validity(root), piece
    # The 3/4 quartet parts the service used to hand to Audiveris.
    for part in ("Viola", "Violin 1", "Violin 2", "Violoncello"):
        assert chosen[f"Beethoven Op18-1 - {part} (OSQ)"] == "homr"
    assert chosen["Adele - Trumpet 1 (MS)"] == "homr"
    assert chosen["Schubert - Mein Piano (MS)"] == "audiveris", "grand staff"


def test_part_with_words_goes_to_the_engine_that_read_them():
    piece = "Schubert - Mein Voice (MS)"
    choice = pipeline.select_engine(prepared_homr(piece), prepared_audiveris(piece))
    assert choice.base == "audiveris" and "words" in choice.reason
    assert choice.scores["homr"] >= choice.scores["audiveris"], "not won on rhythm"

    # Words do not win when the rhythm is clearly worse (more than 0.05).
    bar = note(4) * 4
    sung = note(4) + "".join(
        f"<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>"
        f"<voice>1</voice><lyric><text>la</text></lyric></note>" for _ in range(3))
    clean = write("clean.musicxml", score([one_attributes(4, 4, 4) + bar] + [bar] * 9))
    words = write("words.musicxml", score(
        [one_attributes(4, 4, 4) + sung] + [sung] * 8 + [note(4) * 3]))      # 9/10
    assert pipeline.select_engine(clean, words).base == "homr"
    words = write("words.musicxml", score([one_attributes(4, 4, 4) + sung] + [sung] * 9))
    assert pipeline.select_engine(clean, words).base == "audiveris"


def test_truncated_engine_cannot_outrank_a_complete_one():
    bar = note(4) * 4
    complete = write("complete.musicxml", score(
        [one_attributes(4, 4, 4) + bar] + [bar] * 8 + [note(4) * 3]))   # 9/10 valid
    truncated = write("truncated.musicxml", score(
        [one_attributes(4, 4, 4) + bar] + [bar] * 3))                    # 4/4 valid, 40% there
    choice = pipeline.select_engine(complete, truncated)
    assert choice.base == "homr" and choice.scores == {"homr": 0.9, "audiveris": 0.4}
    assert pipeline.select_engine(None, truncated).base == "audiveris"
    assert pipeline.select_engine(complete, None).base == "homr"
    assert pipeline.select_engine(None, None).base is None


def test_service_and_bench_have_no_engine_choice_of_their_own():
    main_source = (REPO / "app" / "main.py").read_text()
    bench_source = (REPO / "local_bench" / "convert.py").read_text()
    for source in (main_source, bench_source):
        for shared in ("pipeline.prepare_homr(", "pipeline.prepare_audiveris(",
                       "pipeline.finish("):
            assert shared in source, shared
        for own in ("rhythm_validity(", "graft_features(", "_select_engine", "lyrics_of"):
            assert own not in source.replace("pipeline.rhythm_validity(", ""), own


def test_server_and_bench_agree_on_every_cached_piece():
    """Both entry points, every cached piece, the two engine launches
    replaced by the cached outputs: same engine, byte-identical file.
    The page-reading steps are skipped here to stay quick; `replay.py
    --check` runs this with them."""
    for piece in replay.cached_pieces():
        result, status = quiet(replay.replay_server, server(), piece,
                               scratch("server") / piece, project=False)
        mac = quiet(replay.replay_bench, bench(), piece, scratch("bench"),
                    project=False)
        assert status["status"] == "completed", (piece, status.get("error"))
        assert result.read_bytes() == mac.read_bytes(), piece
        assert status["engine"] in ("homr", "fusion", "audiveris"), piece


# --------------------------------------------------------------------------- #
# Engines that fail, and saying so.
# --------------------------------------------------------------------------- #

def test_status_says_which_engine_failed():
    piece = "Adele - Trombone 1"
    _, status = quiet(replay.replay_server, server(), piece,
                      scratch("server") / "ok", project=False)
    assert status["engine_failures"] == {}
    assert status["structure_repair"] == "done"

    _, status = quiet(replay.replay_server, server(), piece,
                      scratch("server") / "no-aud", aud=None, project=False)
    assert status["status"] == "completed" and status["engine"] == "homr"
    assert "audiveris" in status["engine_failures"], status["engine_failures"]
    assert status["structure_repair"] == "skipped"
    assert any("homr stands alone" in w for w in status["warnings"]), status["warnings"]

    _, status = quiet(replay.replay_server, server(), piece,
                      scratch("server") / "no-homr", homr=None, project=False)
    assert status["status"] == "completed" and status["engine"] == "audiveris"
    assert list(status["engine_failures"]) == ["homr"]

    _, status = quiet(replay.replay_server, server(), piece,
                      scratch("server") / "none", homr=None, aud=None, project=False)
    assert status["status"] == "failed"
    assert set(status["engine_failures"]) == {"homr", "audiveris"}
    assert status["engine"] == "none"


def test_failed_step_is_reported_not_swallowed():
    """A repair step that throws leaves the score standing and its name in
    `warnings`, on the service and on the bench alike."""
    real = postprocess.clean_words

    def broken(path):
        raise ValueError("boom")

    postprocess.clean_words = broken
    try:
        result = scratch("xml") / "warned.musicxml"
        report = quiet(pipeline.finish, scratch("empty-work"),
                       prepared_homr("Adele - Trombone 1"), None, result, "Adele - Trombone 1")
    finally:
        postprocess.clean_words = real
    assert result.exists()
    assert any(w.startswith("word cleanup failed: ValueError: boom")
               for w in report["warnings"]), report["warnings"]


# --------------------------------------------------------------------------- #
# The Audiveris runner: page-by-page fallback, timeout, movements.
# --------------------------------------------------------------------------- #

def _mxl(path: Path, measures: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("score.xml", score(measures))


def _with_fake_audiveris(behaviour, run):
    """Swap the JVM launch for `behaviour(source, output_dir)`, which may
    write files as Audiveris would, return a log, or raise."""
    real_run, real_bin = audiveris_local._run, audiveris_local.AUDIVERIS_BIN
    calls = []

    def fake(source, output_dir, timeout, binary=None, tessdata=None):
        calls.append((Path(source).name, timeout))
        return behaviour(Path(source), Path(output_dir)) or ""

    audiveris_local._run = fake
    audiveris_local.AUDIVERIS_BIN = sys.executable     # any file that exists
    try:
        return run(), calls
    finally:
        audiveris_local._run, audiveris_local.AUDIVERIS_BIN = real_run, real_bin


def test_one_unreadable_page_no_longer_loses_the_whole_piece():
    job = scratch("paged-job")
    pages = []
    for i in (1, 2, 3):
        page = job / f"page_{i:03d}.png"
        page.write_bytes(b"png")
        pages.append(page)
    bar = one_attributes(4, 4, 4) + note(4) * 4

    def audiveris(source, output_dir):
        if source.suffix == ".pdf":
            (output_dir / "input.omr").write_bytes(b"book project")
            return "Could not export since transcription did not complete successfully"
        if source.name == "page_002.png":
            return "No system found"                      # the bad sheet
        _mxl(output_dir / f"{source.stem}.mxl", [bar, note(4) * 4])
        (output_dir / f"{source.stem}.omr").write_bytes(b"page project")

    dest = job / "audiveris.musicxml"
    outcome, calls = _with_fake_audiveris(
        audiveris, lambda: audiveris_local.convert(job / "input.pdf", dest, pages=pages))
    assert outcome.path == dest and outcome.paged and outcome.failure is None
    assert outcome.pages_skipped == [2]
    measures = ET.parse(dest).getroot().find("part").findall("measure")
    assert [m.get("number") for m in measures] == ["1", "2", "3", "4"]
    assert [name for name, _ in calls] == ["input.pdf", "page_001.png",
                                           "page_002.png", "page_003.png"]
    assert calls[0][1] == 1800 and calls[1][1] == 900, "the bench's time limits"
    # The structure repair must find the book's project, never a page's.
    assert [p.name for p in job.rglob("*.omr")] == ["input.omr"]
    assert pipeline.project_file(job).name == "input.omr"


def test_audiveris_failures_come_back_with_a_reason():
    job = scratch("failing-job")
    dest = job / "audiveris.musicxml"

    def timeout(source, output_dir):
        raise subprocess.TimeoutExpired("Audiveris", 1800)

    outcome, _ = _with_fake_audiveris(
        timeout, lambda: audiveris_local.convert(job / "input.pdf", dest))
    assert outcome.path is None and "timed out after 1800 s" in outcome.failure

    outcome, _ = _with_fake_audiveris(
        lambda s, o: "Could not initialize TessBaseAPI",
        lambda: audiveris_local.convert(job / "input.pdf", dest))
    assert outcome.path is None and "without OCR" in outcome.failure

    outcome, _ = _with_fake_audiveris(
        lambda s, o: "", lambda: audiveris_local.convert(job / "input.pdf", dest, pages=[]))
    assert outcome.path is None and outcome.failure == "Audiveris could not read any page"

    missing = audiveris_local.convert(job / "input.pdf", dest, binary="/no/such/audiveris")
    assert missing.path is None and "no Audiveris binary" in missing.failure
    assert audiveris_local.convert_musicxml.__defaults__ == (1800,)
    # The structure-only endpoint keeps the limit it had.
    assert audiveris_local.transcribe.__defaults__ == (600,)


def test_every_movement_is_joined_on_the_bench_as_on_the_service():
    """Audiveris exports Beethoven's quartet part as four movements. The
    bench kept the largest (374 of 930 bars); both now join all four."""
    piece = "Beethoven Op18-1 - Viola (OSQ)"
    movements = replay.exported_movements(piece)
    assert len(movements) == 4
    job = scratch("movements-job")

    def audiveris(source, output_dir):
        for mxl in movements:
            shutil.copy(mxl, output_dir / mxl.name)

    dest = job / "audiveris.musicxml"
    outcome, _ = _with_fake_audiveris(
        audiveris, lambda: audiveris_local.convert(job / "input.pdf", dest, work=job))
    assert outcome.path == dest and not outcome.paged
    joined = len(ET.parse(dest).getroot().find("part").findall("measure"))
    largest = len(ET.parse(replay.cached_audiveris(piece)).getroot()
                  .find("part").findall("measure"))
    assert largest == 374 and joined > 900, (largest, joined)


# --------------------------------------------------------------------------- #
# Bar counts: a rest of N bars is N bars, once.
# --------------------------------------------------------------------------- #

def _rest_bar() -> str:
    return note(16, None, whole_bar=True)


def _marked(count: int, body: str = "") -> str:
    return (f"<attributes><measure-style><multiple-rest>{count}</multiple-rest>"
            f"</measure-style></attributes>{body}")


def _bars(path: Path) -> list:
    return ET.parse(path).getroot().find("part").findall("measure")


def _marks(path: Path) -> list[tuple[int, int]]:
    """(measure index, count) of every multirest marker."""
    return [(i, int(m.find(".//multiple-rest").text))
            for i, m in enumerate(_bars(path)) if m.find(".//multiple-rest") is not None]


def test_multirest_is_expanded_once_however_often_the_step_runs():
    """homr writes a rest of 4 bars as one empty measure with the marker;
    expanding gives 4 bars. The expanded form (and Audiveris's, the same
    standard encoding) is left alone, so running the step on a finished
    file, or twice, adds nothing. It used to add N-1 bars every time."""
    path = write("multirest_once.musicxml", score([
        homr_attributes(4, 4, 4) + note(16),
        _marked(4),                                  # homr: one empty measure
        note(16),
        _marked(2, _rest_bar()),                     # standard: marker on a rest bar
        _rest_bar(),
        note(16),
    ]))
    assert postprocess.expand_multirests(path) == 3, "bars added: 4 - 1"
    assert len(_bars(path)) == 9 and _marks(path) == [(1, 4), (6, 2)]
    before = path.read_bytes()
    assert postprocess.expand_multirests(path) == 0
    assert path.read_bytes() == before, "a second pass changes nothing"


def test_beamed_notes_are_not_a_multirest_bar():
    """A multirest bar is one long flat stroke on the middle line with
    nothing crossing it. A double beam of sixteenths is a thick dark run
    there too; its stems cross it, and a stem standing outside the middle
    of the run used to slip past the stem test (Abba Gold Trombone 1 (MS):
    four bars of sixteenths read as rests of 4, 4, 2 and 4 bars)."""
    import numpy as np
    from app import fix_hbars

    il, top = 20, 100
    bottom = top + 4 * il
    centre = (top + bottom) // 2
    page = np.zeros((300, 600), dtype=bool)
    page[centre - 6:centre + 6, 100:500] = True              # the bar
    page[centre - il:centre + il, 98:102] = True             # its end strokes
    page[centre - il:centre + il, 498:502] = True
    assert fix_hbars._bar_shaped(page, 100, 500, centre, top, bottom, il)

    beam = page.copy()
    beam[centre - 3 * il:centre, 140:143] = True             # one stem, near an end
    assert not fix_hbars._bar_shaped(beam, 100, 500, centre, top, bottom, il)

    assert not fix_hbars._bar_shaped(page, 100, 125, centre, top, bottom, il), \
        "a run shorter than a bar is a beam fragment"

    omr = next((replay.RESULTS / "audiveris" / "work"
                / "Abba Gold - Trombone 1 (MS)").glob("*.omr"))
    counts = [h["count"] for h in quiet(fix_hbars.detect_hbars, omr)]
    assert counts == [5, 2, 5, 5], counts                    # what the page prints


def test_chord_with_a_stem_is_not_a_rest_block():
    """An old-style multirest is a solid block standing alone on the
    middle line. Two noteheads a third apart fuse into the same block in
    a scan, but their stem stands right against it (Abba Gold Drum Set,
    last bar: the chords were taken for blocks, and where the number
    reader then found a "15" in the accents above, the bar became a
    15-bar rest)."""
    import numpy as np
    from app import fix_hbars

    il, top = 20, 100
    mid = top + 2 * il
    lo, hi = top - il, top + 5 * il
    rest = np.zeros((300, 300), dtype=bool)
    rest[mid - il:mid + il + 1, 100:114] = True              # the block
    assert fix_hbars._is_solid_block(rest, 100, 114, mid, lo, hi, il)
    chord = rest.copy()
    chord[mid - il:mid + int(2.5 * il), 115:118] = True      # its stem
    assert not fix_hbars._is_solid_block(chord, 100, 114, mid, lo, hi, il)


def test_rests_printed_side_by_side_are_one_run_counted_once():
    """Page: bar 1 music, then rests of 2, 5 and 5 bars in three stacks,
    then music. The XML holds one run of 12 silent bars. Each rest takes
    its own part of the run; none is inserted again (the third used to
    find no span left and was inserted as 5 new bars)."""
    from app import fix_hbars

    path = write("side_by_side.musicxml", score(
        [homr_attributes(4, 4, 4) + note(16)] + [_rest_bar()] * 12 + [note(16)]))
    hbars = [{"stack": 1, "count": 2, "read": True},
             {"stack": 2, "count": 5, "read": True},
             {"stack": 3, "count": 5, "read": True}]
    numbers = [1, 2, 4, 9, 14]          # printed number of each stack's first bar
    quiet(fix_hbars.reconcile, path, hbars, numbers)
    assert len(_bars(path)) == 14
    assert _marks(path) == [(1, 2), (3, 5), (8, 5)]


def test_whole_rest_before_a_multirest_is_not_a_lost_bar():
    """Page: bar 1 music, bar 2 a whole rest, bars 3-6 a rest of 4. The XML
    run starts one bar before the marker; that bar is the printed whole
    rest, not a bar the export lost, so no "?" bar is put in."""
    from app import fix_hbars

    path = write("whole_then_multirest.musicxml", score([
        homr_attributes(4, 4, 4) + note(16), _rest_bar(),
        _marked(4, _rest_bar()), _rest_bar(), _rest_bar(), _rest_bar(), note(16)]))
    quiet(fix_hbars.reconcile, path, [{"stack": 2, "count": 4, "read": True}],
          [1, 2, 3, 7])
    assert len(_bars(path)) == 7
    assert _marks(path) == [(2, 4)]
    assert not any(w.text == "?" for w in ET.parse(path).getroot().iter("words"))


def test_a_signature_standing_alone_is_not_a_bar():
    """A key or time signature with nothing else in its stack is not a
    bar: the courtesy 2/4 after a system's last barline, or a 4/4 between
    a double barline and a repeat sign. Counted as bars they pushed every
    printed number after them one too high, and rests placed by number
    landed a bar late. James Bond Tenor Sax: the numbers at the start of
    every system must be the ones printed there."""
    from app import fix_hbars

    omr = next((replay.RESULTS / "convert" / "James Bond - Tenor Sax").glob("*.omr"))
    hbars = quiet(fix_hbars.detect_hbars, omr)
    numbers = fix_hbars.stack_numbers(omr, hbars)
    starts, previous = [], None
    for stack in fix_hbars._iter_stacks(omr):
        system = (id(stack[0]), round(stack[2]))
        if system != previous:
            starts.append(numbers[stack[7]])
        previous = system
    printed = [1, 11, 15, 21, 28, 33, 39, 47, 55, 64, 70, 78, 89, 96, 101, 109,
               116, 123, 133, 142, 148, 154, 160, 166]
    assert starts == printed, starts


def test_barline_crossed_by_a_slur_is_still_a_barline():
    """A slur or tie drawn through a barline widens the stroke for a few
    rows, ink running out on both sides. That bar line still divides two
    bars (Adele Alto Sax 1 (MS) bar 18|19: the missed barline put every
    later number one low). A stem with its notehead hung on one side is
    not a barline, and neither is a column crossed twice (a time
    signature's digits)."""
    import numpy as np
    from app import fix_hbars

    il, top = 20, 100
    bottom = top + 4 * il
    page = np.zeros((300, 400), dtype=bool)
    for k in range(5):
        page[top + k * il:top + k * il + 2, 0:400] = True     # staff lines
    page[top:bottom + 2, 200:203] = True                       # the barline
    slur = page.copy()
    slur[top + 6:top + 9, 180:225] = True                      # slur through it
    assert fix_hbars._interior_barline_xs(slur, top, bottom, 0, 400, il) == [200]

    stem = page.copy()
    stem[top + 30:top + 46, 182:202] = True                    # head on one side
    assert fix_hbars._interior_barline_xs(stem, top, bottom, 0, 400, il) == []

    digits = slur.copy()
    digits[top + 50:top + 53, 180:225] = True                  # a second crossing
    assert fix_hbars._interior_barline_xs(digits, top, bottom, 0, 400, il) == []


def test_rest_expanded_from_a_misread_count_is_cut_to_the_page():
    """homr read an "8" over a rest the page prints as "4" and expanded it
    to 8 bars; the count is corrected to 4 but the bars stayed 8. The page
    has music in the very next bar, so the run is cut back to 4. Without
    knowing which printed bars hold notes nothing is removed."""
    from app import fix_hbars

    xml = score([homr_attributes(4, 4, 4) + note(16), _marked(8, _rest_bar())]
                + [_rest_bar()] * 7 + [note(16)])
    hbars = [{"stack": 1, "count": 4, "read": True}]
    numbers = [1, 2, 6]
    kept = write("misread_kept.musicxml", xml)
    quiet(fix_hbars.reconcile, kept, hbars, numbers)
    assert len(_bars(kept)) == 10, "no page evidence: never removes a bar"

    cut = write("misread_cut.musicxml", xml)
    quiet(fix_hbars.reconcile, cut, hbars, numbers, stack_sounds=[True, False, True])
    assert len(_bars(cut)) == 6 and _marks(cut) == [(1, 4)]

    after_silence = write("misread_then_whole.musicxml", xml)
    quiet(fix_hbars.reconcile, after_silence, hbars, numbers,
          stack_sounds=[True, False, False, True])
    assert len(_bars(after_silence)) == 7, "a silent bar printed after the rest stays"

    # Silent means Audiveris saw a rest there and no head. A bar where it
    # saw neither (a whole note it missed) is music, so the trim stops.
    import zipfile
    sheet = ('<sheet><system><staff><lines>' + '<line/>' * 5 + '</lines></staff>'
             '<stack left="0" right="10"/><stack left="10" right="20"/>'
             '<stack left="20" right="30"/><part>'
             '<measure><head-chords>1</head-chords></measure>'
             '<measure><rest-chords>2</rest-chords></measure>'
             '<measure></measure></part></system></sheet>')
    omr = scratch("omr") / "silence.omr"
    with zipfile.ZipFile(omr, "w") as z:
        z.writestr("sheet#1/sheet#1.xml", sheet)
    assert fix_hbars.stacks_with_notes(omr) == [True, False, True]


# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Chord names printed above a melody (lead sheets).
# --------------------------------------------------------------------------- #

def _harmony_by_bar(path: Path) -> dict[str, list[str]]:
    """Chord names as written, measure number -> names in order."""
    def alter(text):
        return {"1": "#", "-1": "b"}.get(text or "", "")
    out = {}
    for m in ET.parse(path).getroot().find("part").findall("measure"):
        names = []
        for h in m.findall("harmony"):
            name = h.findtext("root/root-step") + alter(h.findtext("root/root-alter")) \
                + (h.find("kind").get("text") or "")
            if h.find("bass") is not None:
                name += "/" + h.findtext("bass/bass-step") + alter(h.findtext("bass/bass-alter"))
            names.append(name)
        if names:
            out[m.get("number")] = names
    return out


def test_lead_sheet_chord_names_land_on_their_bars_and_notes():
    """Nigunim 74 page 4 prints a chord name over nearly every bar of the
    melody (two or three in a bar, over first and second endings, one
    under a Fine). Each is written as <harmony> before the note it is
    printed over; nothing else in the score changes."""
    from app import lead_chords
    piece = RESULTS_CONVERT / "Nigunim 74"
    result = scratch("lead") / "Nigunim 74.musicxml"
    shutil.copy(piece / "Nigunim 74.musicxml", result)
    written = quiet(lead_chords.place, piece / "Nigunim 74.omr", result)
    got = _harmony_by_bar(result)
    # page 4 as printed, bar by bar (bar 4 is the first ending, 5 the second)
    page4 = {"1": ["Bm", "Dm/A"], "2": ["G", "F#"], "3": ["Bm", "D"],
             "4": ["Bm", "Am", "Bm"], "5": ["Bm", "Am", "Bm"], "6": ["D", "A", "D"],
             "7": ["D", "G", "D"], "8": ["D", "A", "D"], "9": ["D", "A", "D"],
             "10": ["D", "A", "D"], "11": ["D", "G", "D", "A"], "12": ["D", "A", "D"],
             "13": ["D", "Am", "Bm"], "14": ["Bm"], "15": ["Bm", "Em", "F#"],
             "16": ["Bm"], "17": ["Bm", "A7", "D", "F#"], "18": ["Bm", "Am", "Bm"]}
    wrong = {n: got.get(n) for n, want in page4.items() if got.get(n) != want}
    assert not wrong, f"page 4 bars read differently: {wrong}"
    # bar 1: Bm on the first note; Dm/A is printed over the fourth note
    # (the eighth B), with the F of beat 3 a name's width to its right
    first = ET.parse(result).getroot().find("part").find("measure")
    kids = [e for e in first if e.tag in ("harmony", "note")]
    assert kids[0].tag == "harmony" and kids[1].tag == "note"
    assert kids.index(first.findall("harmony")[1]) == 4, "Dm/A is not before the fourth note"
    # pages 5 to 8 print no chord names: no harmony in their bars
    stray = [n for n in got if 19 <= int(n) <= 131]
    assert not stray, f"chord names written where none are printed: bars {stray}"
    assert written >= 66, written
    # nothing else changes, but for the engine's plain-text copy of the
    # names ("D A D" over bar 10), which the harmony replaces
    def words(path):
        return [w.text for w in ET.parse(path).getroot().iter("words")]
    gone = [w for w in words(piece / "Nigunim 74.musicxml") if w not in words(result)]
    assert gone == ["D A D"], gone
    before, after = (ET.parse(p).getroot() for p in (piece / "Nigunim 74.musicxml", result))
    assert len(before.find("part").findall("measure")) == len(after.find("part").findall("measure"))
    assert [ET.tostring(n) for n in before.iter("note")] == [ET.tostring(n) for n in after.iter("note")]
    return f"{written} chord names"


def test_melodic_part_without_chord_names_gains_none():
    """A melodic part whose text above the staff is tempo words,
    dynamics, rehearsal marks and high notes on ledger lines (Gladiator
    flute, Harry Potter tenor sax): no page counts as printing chord
    names, and the score is left byte for byte as it was."""
    from app import lead_chords
    for name in ("Gladiator-flute 1+2", "Harry Potter - Tenor Sax"):
        piece = RESULTS_CONVERT / name
        result = scratch("lead-none") / f"{name}.musicxml"
        shutil.copy(piece / f"{name}.musicxml", result)
        before = result.read_bytes()
        omr = next(piece.glob("*.omr"))
        assert quiet(lead_chords.place, omr, result) == 0, name
        assert result.read_bytes() == before, name


def test_finish_places_chord_names_from_the_page():
    """The chord-name step is one of the marks placed from the page, so
    the server and the bench both run it."""
    import inspect
    assert "lead_chords.place" in inspect.getsource(pipeline._repair_structure)


# --------------------------------------------------------------------------- #
# Marks checked against the page, and a booklet of tunes (Nigunim 74).
# --------------------------------------------------------------------------- #

def _nigunim_with_page_starts(name: str) -> tuple[Path, Path]:
    from app import page_ink
    piece = RESULTS_CONVERT / "Nigunim 74"
    result = scratch(name) / "merged.musicxml"
    shutil.copy(piece / "merged.musicxml", result)
    assert page_ink.mark_page_starts(result) == 6
    return piece / "Nigunim 74.omr", result


def _by_page(result: Path, find) -> list[list[int]]:
    """Per engine page, the page-relative measure indexes `find(measure)`
    is true for."""
    from app import page_ink
    measures = ET.parse(result).getroot().find("part").findall("measure")
    starts = page_ink.page_starts(measures) + [len(measures)]
    return [[i - a for i in range(a, b) if find(measures[i])]
            for a, b in zip(starts, starts[1:])]


def test_fermatas_stay_only_where_the_page_prints_them():
    """homr reads the chord names over Nigunim 74's first tune ("D A D")
    as fermatas: 13 in bars where the page prints none. The page prints
    two, both in the third tune (page 6), over the whole notes of its
    first and second endings, and those two stay."""
    from app import page_ink
    omr, result = _nigunim_with_page_starts("fermata")
    kept, removed = page_ink.check_fermatas(omr, result, [])
    assert (kept, removed) == (2, 11), (kept, removed)
    on = _by_page(result, lambda m: m.find(".//fermata") is not None)
    assert on == [[], [], [7, 8], [], [], []], on


def test_dynamics_read_off_words_are_not_printed():
    """Audiveris reads the "F" of "F#", the "F" of "Fine" and letters of a
    Hebrew dedication as p, sf and pp. A dynamic standing on its own keeps
    its place: page 6's p, f, sf, sf, and a page full of real dynamics
    (Gladiator flute) loses none of its p / f / ff / mp to the rule."""
    from app import page_ink
    omr = RESULTS_CONVERT / "Nigunim 74" / "Nigunim 74.omr"
    own = [(d[4], d[3]) for d in page_ink.omr_dynamics(omr, text=False)]
    assert own == [("sheet#6", "p"), ("sheet#6", "f"), ("sheet#6", "sf"), ("sheet#6", "sf")], own
    words = sorted(d[4] for d in page_ink.omr_dynamics(omr, text=True))
    assert words == ["sheet#4", "sheet#7", "sheet#7", "sheet#9"], words
    flute = next((RESULTS_CONVERT / "Gladiator-flute 1+2").glob("*.omr"))
    kept = [d[3] for d in page_ink.omr_dynamics(flute, text=False)]
    assert len(kept) >= 24 and {"p", "f", "ff", "mp"} <= set(kept), kept


def test_dynamics_in_the_score_must_be_printed_on_their_bar():
    """Every dynamic of the fused Nigunim score that the page does not
    print goes (the engine's p over "F#", sf over "Fine"); the third
    tune's p, f, sf, sf are there, on bars 1 and 10 of its page."""
    from app import page_ink
    omr, result = _nigunim_with_page_starts("dynamics")
    shutil.copy(RESULTS_CONVERT / "Nigunim 74" / "audiveris.musicxml", scratch("dynamics") / "a.xml")
    # the fusion graft is what brings the engine's dynamics over
    quiet(postprocess.graft_features, result, scratch("dynamics") / "a.xml")
    quiet(page_ink.check_dynamics, omr, result, [])
    found = _by_page(result, lambda m: m.find(".//dynamics") is not None)
    assert found == [[], [], [0, 9], [], [], []], found
    kinds = sorted(c.tag for d in ET.parse(result).getroot().iter("dynamics") for c in d)
    assert kinds == ["f", "p", "sf", "sf"], kinds


def test_meter_change_with_no_signature_printed_is_dropped():
    """homr reads the heavy bar and dots of a repeat sign that opens a
    system as 8/8 or 16/16: five such changes in Nigunim 74, none printed.
    Each page's own 4/4 and the last tune's 6/8 stay."""
    from app import page_ink
    omr, result = _nigunim_with_page_starts("time")
    kept, removed = page_ink.check_time_changes(omr, result, [])
    assert removed == 5, (kept, removed)
    times = [(t.findtext("beats"), t.findtext("beat-type"))
             for t in ET.parse(result).getroot().iter("time")]
    assert times == [("4", "4")] * 5 + [("6", "8")], times


def test_booklet_pages_are_tunes_and_one_piece_stays_one():
    """Nigunim 74 prints a tune per page: each first system opens with a
    time signature under a title block. A piece over several pages is one
    tune however its pages begin: a meter change at a page turn (Harry
    Potter p3), a running header, a page of a conductor score."""
    from app import tunes
    omr = RESULTS_CONVERT / "Nigunim 74" / "Nigunim 74.omr"
    assert tunes.detect(omr, []) == [0, 1, 2, 3, 4, 5]
    for name in ("Harry Potter - Tenor Sax", "Shem Tov Levi - Electric Piano",
                 "Avihu Medina - Drum Set", "Gladiator-flute 1+2",
                 "Heal the World - Conductor", "Danzón Nº 2 - Piano"):
        omr = next((RESULTS_CONVERT / name).glob("*.omr"))
        assert tunes.detect(omr, []) == [0], name


def test_tunes_are_laid_out_and_split():
    """Two marked tunes in one score: the second starts a new page at its
    own bar 0 (a pickup, as printed) with key, time and title, the first
    ends on a final barline, the second's D.C. goes back to its own start;
    split writes each as a file of its own with a plain D.C."""
    from app import tunes
    bar = note(4) * 4
    first = [one_attributes(4, 4, 4) + "<attributes><key><fifths>2</fifths></key></attributes>" + bar,
             bar]
    second = ['<attributes><divisions>4</divisions></attributes>' + note(4), bar,
              bar + '<direction><direction-type><words>D.C.</words></direction-type>'
                    '<sound dacapo="yes"/></direction><barline location="right">'
                    '<bar-style>light-heavy</bar-style><repeat direction="backward"/></barline>']
    path = write("tunes.musicxml", score(first + second))
    tree = ET.parse(path)
    measures = tree.getroot().find("part").findall("measure")
    measures[2].set(tunes.TUNE_START, "2")
    measures[2].set(tunes.TUNE_TITLE, "ניגון • 6")
    tree.write(path, encoding="UTF-8", xml_declaration=True)
    assert tunes.write(path) == 2
    measures = ET.parse(path).getroot().find("part").findall("measure")
    assert [m.get("number") for m in measures] == ["1", "2", "0", "1", "2"]
    assert measures[2].get("implicit") == "yes"
    assert measures[2].find("print").get("new-page") == "yes"
    assert measures[1].find("barline/bar-style").text == "light-heavy"
    assert measures[2].find("attributes/key/fifths").text == "2"
    # its repeat goes back to its own first bar, not into the first tune
    assert measures[2].find("barline[@location='left']/repeat").get("direction") == "forward"
    assert measures[2].find("attributes/time/beats").text == "4"
    assert measures[2].find("direction/direction-type/words").text == "ניגון • 6"
    assert not any(tunes.TUNE_START in m.attrib for m in measures)
    assert measures[4].find(".//sound").get("dalsegno") == "start-2"
    assert measures[2].find("sound").get("segno") == "start-2"
    files = tunes.split(path, scratch("tunes-split"))
    assert [f.name for f in files] == ["tunes - 1.musicxml", "tunes - 2.musicxml"]
    two = ET.parse(files[1]).getroot()
    assert two.findtext("work/work-title") == "ניגון • 6"
    ms = two.find("part").findall("measure")
    assert len(ms) == 3 and ms[0].find("print") is None
    assert ms[-1].find(".//sound").get("dacapo") == "yes"
    assert not any(s.get("segno") for s in two.iter("sound"))


def test_single_piece_is_left_as_one_by_the_tune_steps():
    """A score with no tune marks comes out of `write` byte for byte."""
    from app import tunes
    path = write("one-tune.musicxml", score([one_attributes(4, 4, 4) + note(16), note(16)]))
    before = path.read_bytes()
    assert tunes.write(path) == 0
    assert path.read_bytes() == before
    assert tunes.split(path, scratch("one-split")) == []


def test_segno_and_coda_go_on_barlines_in_shared_code_once():
    """MuseScore draws a sign that is only a direction as small text. The
    helper that also puts it on the bar's left barline lives in
    structure_marks, the melodic pipeline runs it, and the drum writer
    calls it instead of keeping a copy."""
    import inspect
    from app import structure_marks
    assert hasattr(structure_marks, "segno_coda_on_barlines")
    drum = (REPO / "local_bench" / "drum_grid.py").read_text()
    assert "def segno_coda_on_barlines" not in drum
    assert "from structure_marks import segno_coda_on_barlines" in drum
    assert "segno_coda_on_barlines" in inspect.getsource(pipeline._repair_structure)
    sign = ('<direction placement="above"><direction-type><segno/></direction-type>'
            '<sound segno="segno"/></direction>')
    path = write("segno.musicxml", score([one_attributes(4, 4, 4) + note(16), sign + note(16)]))
    assert structure_marks.segno_coda_on_barlines(path) == 1
    second = ET.parse(path).getroot().find("part").findall("measure")[1]
    assert second.find("barline[@location='left']/segno") is not None
    assert second.find("direction/direction-type/segno") is not None


# --------------------------------------------------------------------------- #
# Beat slashes and chord names of a comping part.
# --------------------------------------------------------------------------- #

def _staff_system(width: int = 900, il: int = 18, top: int = 300):
    """A page of ink with one five-line staff, and the Audiveris system
    element that describes it (lines, one stack)."""
    import numpy as np
    ink = np.zeros((top + 10 * il, width), bool)
    for k in range(5):
        ink[top + k * il:top + k * il + 2, 20:width - 20] = True
    lines = "".join(
        f'<line thickness="2"><point x="20" y="{top + k * il}"/><point x="{width - 20}" y="{top + k * il}"/></line>'
        for k in range(5))
    el = ET.fromstring(f'<system><part><staff id="1" left="20" right="{width - 20}"><lines>{lines}</lines>'
                       f'</staff></part><stack left="20" right="{width - 20}"/></system>')
    return ink, el


def _draw_slash(ink, x: int, top: int, il: int, stem: bool = False) -> None:
    """A beat slash from the fourth line up to the second, rising to the
    right; with `stem`, a stem down from its foot."""
    import numpy as np
    h = 2 * il
    for k in range(h):
        y = top + 3 * il - k
        xx = x + int(k * 0.8)
        ink[y - 2:y + 3, xx:xx + 6] = True
    if stem:
        ink[top + 3 * il:top + 6 * il, x:x + 2] = True


def test_slash_finder_is_shared_and_tells_a_stemmed_slash():
    """The chord-chart reader and the melodic pipeline find slashes with
    one function (in app/slash_bars.py). A stem down from a slash's foot
    makes it a rhythm slash, which the slash-bar step leaves alone."""
    from app import slash_bars
    from app.chord_names import System
    chart = (REPO / "local_bench" / "chord_chart.py").read_text()
    assert "def read_slashes" not in chart and "from slash_bars import read_slashes" in chart
    il, top = 18, 300
    ink, el = _staff_system(il=il, top=top)
    for k, x in enumerate((150, 300, 450, 600)):
        _draw_slash(ink, x, top, il, stem=k == 2)
    s = System(ink, el, 0.0)
    found = slash_bars.read_slashes(s, [])
    assert len(found) == 4, found
    assert [slash_bars.stemmed(s, f) for f in found] == [False, False, True, False]


def _two_staff_bar(staff1: str, number: int) -> str:
    return (f'<measure number="{number}">' + staff1 + backup(16)
            + '<note><pitch><step>A</step><octave>2</octave></pitch><duration>16</duration>'
              '<voice>5</voice><type>whole</type><staff>2</staff></note></measure>')


def test_slash_bars_fill_only_an_empty_staff_with_one_slash_per_beat():
    """A printed bar of four plain slashes in 4/4 becomes four slash-head
    quarters on staff 1 when the score has nothing played there (a rest
    the engines wrote gives way). A bar with a note on staff 1 keeps it,
    and three slashes in a 4/4 bar are no bar of beat slashes."""
    from app import slash_bars
    attrs = ('<attributes><divisions>4</divisions><key><fifths>3</fifths></key>'
             '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
             '<clef number="1"><sign>G</sign><line>2</line></clef>'
             '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    rest = '<note><rest/><duration>16</duration><voice>1</voice><staff>1</staff></note>'
    played = '<note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><staff>1</staff></note>'
    bars = [attrs + rest, rest, played, rest]
    xml = ('<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list>'
           '<score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">'
           + "".join(_two_staff_bar(b, n) for n, b in enumerate(bars, start=1)) + "</part></score-partwise>")
    path = write("slash-bars.musicxml", xml)
    four = [{"x": 0, "cx": 0, "open": None, "stem": False}] * 4
    page = [{"sheet_name": "sheet#1", "number": 1, "slashes": four},
            {"sheet_name": "sheet#1", "number": 2, "slashes": four},
            {"sheet_name": "sheet#1", "number": 3, "slashes": four},
            {"sheet_name": "sheet#1", "number": 4, "slashes": four[:3]}]
    real = slash_bars.slash_bars
    slash_bars.slash_bars = lambda omr, hbars: page
    try:
        assert slash_bars.place(Path("unused.omr"), path, hbars=[]) == 2
    finally:
        slash_bars.slash_bars = real
    ms = ET.parse(path).getroot().find("part").findall("measure")

    def staff1(m):
        return [n for n in m.findall("note") if n.findtext("staff") == "1"]
    for m in ms[:2]:
        heads = staff1(m)
        assert [n.findtext("notehead") for n in heads] == ["slash"] * 4
        assert all(n.findtext("type") == "quarter" and n.findtext("duration") == "4" for n in heads)
        assert all(n.findtext("pitch/step") == "B" and n.find("pitch/alter") is None for n in heads)
        # staff 2 is untouched and still starts at the top of the bar
        assert m.find("backup").findtext("duration") == "16"
        assert [n.findtext("staff") for n in m.findall("note")][-1] == "2"
    assert staff1(ms[2])[0].findtext("pitch/step") == "C" and staff1(ms[2])[0].find("notehead") is None
    assert staff1(ms[3])[0].find("rest") is not None


def test_a_rhythm_slash_takes_its_length_from_its_stem_and_flag():
    """A stemmed slash with a bare stem is a quarter; one flag on the
    stem makes it an eighth. Staff lines the column beside the stem
    crosses are not flags."""
    from app import rhythm_slashes
    from app.chord_names import System
    il, top = 18, 300
    ink, el = _staff_system(il=il, top=top)
    for x in (150, 400):
        _draw_slash(ink, x, top, il, stem=True)
    tip = top + 6 * il
    for k in range(int(1.3 * il)):      # a flag up and right from the stem's tip
        y = tip - k
        ink[y - 2:y + 2, 400 + int(k * 0.8):400 + int(k * 0.8) + 4] = True
    s = System(ink, el, 0.0)
    found = rhythm_slashes.read_slashes(s, [])
    assert len(found) == 2, found
    lengths = []
    for f in found:
        stem = rhythm_slashes._stem(s, f)
        assert stem is not None and stem[0] == "down", stem
        f["stem"], f["stem_x"], f["tip"] = stem
        f["flags"] = rhythm_slashes._flags(s, *stem, f)
        lengths.append(rhythm_slashes._length(f))
    from fractions import Fraction
    assert lengths == [Fraction(1), Fraction(1, 2)], lengths


def _rhythm_bar() -> ET.Element:
    """Shem Tov bar 58 as Audiveris left it: staff 1 only the rests, the
    slash heads missing; staff 2 over two voices (divisions 4, 4/4)."""
    def rest(d, v, st, x):
        return (f'<note default-x="{x}"><rest/><duration>{d}</duration><voice>{v}</voice>'
                f'<staff>{st}</staff></note>')

    def g2(d, x):
        return (f'<note default-x="{x}"><pitch><step>G</step><octave>2</octave></pitch>'
                f'<duration>{d}</duration><voice>5</voice><staff>2</staff></note>')
    return ET.fromstring(
        '<measure number="58"><forward><duration>4</duration><voice>1</voice><staff>1</staff></forward>'
        '<harmony><root><root-step>G</root-step></root><kind>minor-seventh</kind></harmony>'
        + rest(4, 1, 1, 86) + rest(2, 1, 1, 127) + rest(4, 1, 1, 189) + backup(14)
        + g2(4, 43) + rest(4, 5, 2, 86) + rest(2, 5, 2, 127) + g2(2, 159) + backup(12)
        + '<forward><duration>10</duration><voice>6</voice><staff>2</staff></forward>'
        + rest(4, 6, 2, 189) + '</measure>')


def test_rhythm_slashes_fill_the_rests_holes_only_when_the_bar_adds_up():
    """Bar 58 of Shem Tov: slash quarter, quarter rest, eighth rest, slash
    eighth, quarter rest. The slashes go in between the rests by x as one
    voice; one slash missing from the page reading leaves the bar short,
    and then nothing is written."""
    from fractions import Fraction
    from app import rhythm_slashes
    m = _rhythm_bar()
    groups = rhythm_slashes._groups(m, "1")
    rests = [(1240.0, Fraction(1)), (1319.0, Fraction(1, 2)), (1430.0, Fraction(1))]
    slashes = [{"x": 1166.0, "stem": "down", "length": Fraction(1)},
               {"x": 1373.0, "stem": "down", "length": Fraction(1, 2)}]
    items = rhythm_slashes._rhythm(18.0, rests, slashes, groups, 4, Fraction(4))
    assert items is not None
    kinds = ["slash" if isinstance(it, dict) else "rest" for _x, it in items]
    assert kinds == ["slash", "rest", "rest", "slash", "rest"], kinds
    assert rhythm_slashes._rhythm(18.0, rests, slashes[:1], groups, 4, Fraction(4)) is None
    # a plain beat slash among them is not rhythm notation
    plain = [dict(slashes[0], stem=None), slashes[1]]
    assert rhythm_slashes._rhythm(18.0, rests, plain, groups, 4, Fraction(4)) is None
    # rests the score holds that are not the page's rests: left alone
    assert rhythm_slashes._rhythm(18.0, rests[:2], slashes, groups, 4, Fraction(4)) is None


def test_rhythm_bar_staves_become_one_voice_each_and_keep_their_marks():
    """After the slashes are written, staff 1 is one voice of five that
    lays end to end to the bar, the chord name keeps its time in the
    bar, and staff 2's notes and rests (scattered over voices 5
    and 6) become one voice in x order, because they add up to the bar."""
    from fractions import Fraction
    from app import rhythm_slashes
    m = _rhythm_bar()
    rests = rhythm_slashes._groups(m, "1")
    note = rhythm_slashes._slash_note
    seq = [[note("B", -1, 4, Fraction(1), 4, "1", "down", 42)], rests[0], rests[1],
           [note("B", -1, 4, Fraction(1, 2), 4, "1", "down", 157)], rests[2]]
    rhythm_slashes._rebuild(m, "1", seq, "1")
    other = rhythm_slashes._one_voice(m, "2", 16)
    assert other is not None
    rhythm_slashes._rebuild(m, "2", other, "5")
    tags = [el.tag for el in m]
    # the chord name stood after a forward of one beat: it keeps that time
    assert tags[:3] == ["note", "harmony", "note"] and "forward" not in tags, tags
    s1 = [n for n in m.findall("note") if n.findtext("staff") == "1"]
    s2 = [n for n in m.findall("note") if n.findtext("staff") == "2"]
    assert [n.findtext("notehead") for n in s1] == ["slash", None, None, "slash", None]
    assert [n.findtext("type") for n in s1 if n.findtext("notehead")] == ["quarter", "eighth"]
    assert sum(int(n.findtext("duration")) for n in s1) == 16
    assert {n.findtext("voice") for n in s2} == {"5"}
    assert [n.get("default-x") for n in s2] == ["43", "86", "127", "159", "189"]
    assert m.find("backup").findtext("duration") == "16"
    # staff 2 that does not add up stays as it was
    short = _rhythm_bar()
    short.remove(short.findall("note")[-1])
    assert rhythm_slashes._one_voice(short, "2", 16) is None


def test_a_head_on_a_ledger_line_is_told_from_one_in_the_space_beside_it():
    """The low head of an octave drawn ON the second ledger line under the
    bass staff: its ink is centred on that line and the line shows past
    the head on both sides. A head in the space between two ledgers is
    centred on no line, and a line no longer than the head is no ledger."""
    import numpy as np
    from app import ledger_heads
    il = 18
    ink = np.zeros((300, 300), bool)
    for y in (100, 136):                          # two ledger lines, 2 il apart
        ink[y - 1:y + 2, 90:131] = True
    on = (99, 127, 22, 20)                         # head centred on y = 136
    yy, xx = np.ogrid[:300, :300]
    ink |= ((xx - 110) / 11.0) ** 2 + ((yy - 136) / 9.0) ** 2 <= 1
    rows = ledger_heads._head_rows(ink, on, il)
    assert rows is not None and abs((rows[0] + rows[1]) / 2 - 136) <= 0.2 * il, rows
    assert ledger_heads._ledger_at(ink, on, 136, il, 2)
    assert not ledger_heads._ledger_at(ink, on, 118, il, 2)
    space = np.zeros((300, 300), bool)
    for y in (100, 136):
        space[y - 1:y + 2, 90:131] = True
    space |= ((xx - 110) / 11.0) ** 2 + ((yy - 118) / 9.0) ** 2 <= 1
    rows = ledger_heads._head_rows(space, (99, 109, 22, 20), il)
    assert rows is not None and abs((rows[0] + rows[1]) / 2 - 136) > 0.2 * il, rows
    bare = np.zeros((300, 300), bool)
    bare[135:138, 99:121] = True                  # a line only as wide as the head
    bare |= ((xx - 110) / 11.0) ** 2 + ((yy - 136) / 9.0) ** 2 <= 1
    assert not ledger_heads._ledger_at(bare, on, 136, il, 2)


def test_capital_height_is_the_height_names_start_with():
    """In a jazz font the small raised figures and the lower-case letters
    outnumber the capitals ("Amaj9": one capital, four small letters).
    The capital is the height most names start with."""
    from types import SimpleNamespace
    import numpy as np
    from app import chord_names
    parts, x = [], 0
    for _name in range(8):
        parts.append({"x": x, "y": 40, "w": 16, "h": 34})              # the capital
        for k in range(4):                                               # "maj9", raised
            parts.append({"x": x + 18 + 13 * k, "y": 40, "w": 12, "h": 20})
        x += 300
    names = SimpleNamespace(parts=parts, box=np.zeros((120, 2400), np.uint8))
    system = SimpleNamespace(il=17.6)
    assert chord_names.letter_height([system], [names]) == 34


def test_sus_with_its_u_lost_is_still_sus():
    from app.chord_names import parse_chord, tidy
    assert parse_chord(tidy("Ess4)"))["kind"] == "suspended-fourth"


def test_words_read_off_a_chord_name_leave_with_it():
    """Audiveris reads a chord name's ink as a word too ("Amaj9" as
    "Amajs", "Dm" as "Om"). When the name becomes a harmony, a direction
    whose every word is such a reading goes; other words stay."""
    from app import lead_chords
    page = {"words": [("Om", (100, 50, 140, 80)), ("3m7", (300, 50, 360, 80)),
                      ("Fine", (600, 50, 660, 80))],
            "names": [{"box": (98, 48, 140, 82), "il": 18}, {"box": (300, 50, 361, 80), "il": 18}]}
    words = lead_chords._name_words(page)
    assert {"Om", "3m7"} <= words and "Fine" not in words

    def direction(text):
        return ET.fromstring(f"<direction><direction-type><words>{text}</words></direction-type></direction>")
    assert lead_chords._name_direction(direction("Om"), words)
    assert lead_chords._name_direction(direction("3m"), words)        # as the word cleanup left it
    assert not lead_chords._name_direction(direction("Fine"), words)


def test_key_for_both_staves_after_a_key_for_one_is_kept():
    """A grand staff whose left hand changes key a bar early (a key for
    staff 2 alone), then both staves (a key with no number): the second
    is news to the right hand and stays."""
    attrs = ('<attributes><divisions>4</divisions><key><fifths>-1</fifths></key>'
             '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>')
    pitch = '<note><pitch><step>A</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><staff>1</staff></note>'
    bars = [attrs + pitch,
            '<attributes><key number="2"><fifths>3</fifths></key></attributes>' + pitch,
            '<attributes><key><fifths>3</fifths></key></attributes>' + pitch]
    path = write("staff-keys.musicxml", score(bars))
    postprocess.drop_phantom_clef_changes(path)
    ms = ET.parse(path).getroot().find("part").findall("measure")
    assert ms[2].find("attributes/key") is not None


def _grand_staff(measures: list[str]) -> str:
    head = ("<attributes><divisions>4</divisions><key><fifths>-1</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    return score([head + measures[0]] + measures[1:])


def _pitched(step: str, octave: int, staff: int, duration: int = 16,
             chord: bool = False, accidental: str | None = None) -> str:
    return (f"<note>{'<chord/>' if chord else ''}<pitch><step>{step}</step>"
            f"<octave>{octave}</octave></pitch><duration>{duration}</duration>"
            f"<voice>{1 if staff == 1 else 5}</voice><type>whole</type>"
            + (f"<accidental>{accidental}</accidental>" if accidental else "")
            + f"<staff>{staff}</staff></note>")


def _pitches(path: Path) -> list[list[str]]:
    out = []
    for m in ET.parse(path).getroot().find("part").findall("measure"):
        bar = []
        for n in m.findall("note"):
            p = n.find("pitch")
            if p is not None:
                bar.append(p.findtext("step") + (p.findtext("alter") or "")
                           + p.findtext("octave") + "/" + n.findtext("staff"))
        out.append(bar)
    return out


def _clefs(path: Path) -> list[tuple[int, str, str]]:
    return [(i, c.get("number"), c.findtext("sign") + c.findtext("line"))
            for i, m in enumerate(ET.parse(path).getroot().find("part").findall("measure"))
            for c in m.iter("clef")]


def test_baritone_clef_in_mid_part_is_a_misread_and_its_notes_are_repitched():
    """A stacked chord read as an F clef on the middle line: the clef goes,
    and the notes the engine pitched against it take the pitch their place
    has in the treble clef really in force (key of one flat: a B is B-flat
    unless the note prints its own sign). The lower staff is untouched."""
    from app import cross_staff
    misread = '<attributes><clef number="1"><sign>F</sign><line>3</line></clef></attributes>'
    path = write("baritone.musicxml", _grand_staff([
        _pitched("C", 5, 1) + backup(16) + _pitched("C", 3, 2),
        misread + _pitched("A", 2, 1) + _pitched("D", 3, 1, chord=True)
        + _pitched("C", 3, 1, chord=True, accidental="natural")
        + backup(16) + _pitched("C", 2, 2),
        _pitched("F", 3, 1) + backup(16) + _pitched("F", 2, 2),
    ]))
    assert cross_staff.drop_misread_baritone_clefs(path) == 1
    assert _clefs(path) == [(0, "1", "G2"), (0, "2", "F4")]
    # bottom line of the baritone clef is B2, of the treble clef E4:
    # A2 -> D4, D3 -> G4, C3 (natural printed) -> F4, next bar F3 -> B-4
    assert _pitches(path) == [["C5/1", "C3/2"], ["D4/1", "G4/1", "F4/1", "C2/2"],
                              ["B-14/1", "F2/2"]]
    assert cross_staff.drop_misread_baritone_clefs(path) == 0


def test_part_that_begins_in_baritone_clef_keeps_it():
    from app import cross_staff
    head = ("<attributes><divisions>4</divisions>"
            "<clef><sign>F</sign><line>3</line></clef></attributes>")
    path = write("baritone-part.musicxml", score([head + note(16), note(16)]))
    before = path.read_text()
    assert cross_staff.drop_misread_baritone_clefs(path) == 0
    assert path.read_text() == before


def test_clef_change_of_one_staff_is_not_a_repeat_of_the_other_staffs_clef():
    """The lower staff of a grand staff changing to the treble clef is a
    real change even though the upper staff is already in treble; and a
    clef change that governs no note of ITS staff is dropped even when the
    other staff sounds."""
    misread = '<attributes><clef number="1"><sign>F</sign><line>4</line></clef></attributes>'
    lower_treble = '<attributes><clef number="2"><sign>G</sign><line>2</line></clef></attributes>'
    lower_bass = '<attributes><clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
    rest_bar = "<note><rest/><duration>16</duration><voice>1</voice><staff>1</staff></note>"
    path = write("two-staff-clefs.musicxml", _grand_staff([
        _pitched("C", 5, 1) + backup(16) + _pitched("C", 3, 2),
        lower_treble + _pitched("C", 5, 1) + backup(16) + _pitched("A", 4, 2),
        lower_bass + _pitched("C", 5, 1) + backup(16) + _pitched("C", 3, 2),
        misread + rest_bar + backup(16) + rest_bar.replace("<staff>1", "<staff>2"),
        rest_bar + backup(16) + _pitched("C", 3, 2),
    ]))
    postprocess.drop_phantom_clef_changes(path)
    assert _clefs(path) == [(0, "1", "G2"), (0, "2", "F4"), (1, "2", "G2"), (2, "2", "F4")]



def _project(path: Path, systems: list[str], ink=None) -> Path:
    """A one-sheet Audiveris project from hand-written <system> bodies."""
    import io
    import numpy as np
    from PIL import Image
    sheet = ('<sheet><scale><interline main="18"/></scale><page>'
             + "".join(systems) + "</page></sheet>")
    image = np.full((400, 1000), 255, np.uint8) if ink is None else ink
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("sheet#1/sheet#1.xml", sheet)
        z.writestr("sheet#1/BINARY.png", buffer.getvalue())
    return path


def _staff_xml(sid: int, top: float) -> str:
    lines = "".join(f'<line><point x="100" y="{top + 18 * k}"/><point x="900" y="{top + 18 * k}"/></line>'
                    for k in range(5))
    return f'<staff id="{sid}" left="100" right="900"><lines>{lines}</lines></staff>'


def _beamed_bar_system(heads: list[tuple[int, int, int, str]], extra: str = "") -> str:
    """One system, one bar 100-900, heads (x, staff id, pitch, shape) each on
    its own stem under one 16th beam pair (two beams)."""
    inters, rels, chords = [], [], []
    nid = 1000
    inters.append('<beam id="1"><bounds x="100" y="150" w="800" h="9"/></beam>')
    inters.append('<beam id="2"><bounds x="100" y="162" w="800" h="9"/></beam>')
    inters.append('<beam-group id="3"><bounds x="100" y="150" w="800" h="20"/></beam-group>')
    rels += ['<relation source="3" target="1"><containment/></relation>',
             '<relation source="3" target="2"><containment/></relation>']
    for x, staff, pitch, shape in heads:
        head, stem, chord = nid, nid + 1, nid + 2
        nid += 3
        inters.append(f'<head shape="{shape}" staff="{staff}" pitch="{pitch}" id="{head}">'
                      f'<bounds x="{x}" y="100" w="24" h="20"/></head>')
        inters.append(f'<stem id="{stem}"><bounds x="{x}" y="100" w="4" h="60"/></stem>')
        inters.append(f'<head-chord staff="{staff}" id="{chord}"><bounds x="{x}" y="100" w="24" h="60"/></head-chord>')
        rels += [f'<relation source="{chord}" target="{head}"><containment/></relation>',
                 f'<relation source="{chord}" target="{stem}"><chord-stem/></relation>',
                 f'<relation source="1" target="{stem}"><beam-stem/></relation>',
                 f'<relation source="2" target="{stem}"><beam-stem/></relation>']
        chords.append(str(chord))
    return ('<system id="1"><stack left="100" right="900"/><part>'
            + _staff_xml(1, 50) + _staff_xml(2, 250)
            + f'<measure id="1"><head-chords>{" ".join(chords)}</head-chords></measure></part>'
            + f'<sig><inters>{"".join(inters)}{extra}</inters><relations>{"".join(rels)}</relations></sig>'
            + "</system>")


def _treble_grand_staff(measures: list[str]) -> str:
    head = ("<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>1</beats><beat-type>4</beat-type></time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>G</sign><line>2</line></clef></attributes>')
    return score([head + measures[0]] + measures[1:])


def test_bar_the_export_left_empty_is_written_from_the_project_heads():
    """A beamed run Audiveris could not time is exported empty; its project
    holds every head with its staff. Each head goes on its own staff (a beam
    crossing between the staves), pitched against that staff's clef."""
    from app import cross_staff
    heads = [(200, 2, 3, "NOTEHEAD_BLACK"), (400, 2, -1, "NOTEHEAD_BLACK"),
             (600, 1, -2, "NOTEHEAD_BLACK"), (800, 1, -5, "NOTEHEAD_BLACK")]
    omr = _project(scratch("omr") / "beamed.omr", [_beamed_bar_system(heads)])
    path = write("empty-bar.musicxml", _treble_grand_staff(["<forward><duration>4</duration></forward>"]))
    assert cross_staff.write_empty_bars_from_project(path, omr) == 4
    # treble clef: pitch 0 = B4 (middle line), +3 = F4, -1 = C5, -2 = D5, -5 = G5
    assert _pitches(path) == [["F4/2", "C5/2", "D5/1", "G5/1"]]
    notes = ET.parse(path).getroot().find("part/measure").findall("note")
    assert [n.findtext("type") for n in notes] == ["16th"] * 4
    assert [n.findtext("beam") for n in notes] == ["begin", "continue", "continue", "end"]
    assert ET.parse(path).getroot().find("part/measure/forward") is None


def test_empty_bar_with_a_void_head_or_a_second_bar_is_left_empty():
    from app import cross_staff
    heads = [(200, 2, 3, "NOTEHEAD_VOID"), (400, 2, -1, "NOTEHEAD_BLACK")]
    omr = _project(scratch("omr") / "void.omr", [_beamed_bar_system(heads)])
    path = write("empty-void.musicxml", _treble_grand_staff(["<forward><duration>4</duration></forward>"]))
    assert cross_staff.write_empty_bars_from_project(path, omr) == 0
    # the export has two bars in the system, the project one: no pairing
    heads = [(200, 2, 3, "NOTEHEAD_BLACK"), (400, 2, -1, "NOTEHEAD_BLACK")]
    omr = _project(scratch("omr") / "two.omr", [_beamed_bar_system(heads)])
    path = write("empty-two.musicxml", _treble_grand_staff(
        ["<forward><duration>4</duration></forward>", "<forward><duration>4</duration></forward>"]))
    assert cross_staff.write_empty_bars_from_project(path, omr) == 0


def _draw_ottava(ink, x0: int, x1: int, y: int, eight: bool = True, hook: bool = True) -> None:
    import cv2
    if eight:
        cv2.circle(ink, (x0 - 30, y - 10), 7, 0, 3)
        cv2.circle(ink, (x0 - 30, y + 6), 8, 0, 3)
    x = x0
    while x + 10 < x1:
        ink[y - 3:y + 3, x:x + 12] = 0
        x += 20
    if hook:
        ink[y - 3:y + 25, x1 - 4:x1 + 2] = 0


def _ottava_case(name: str, voice: int | None = None, extra: str = "", **kw):
    import numpy as np
    from app import cross_staff
    ink = np.full((400, 1000), 255, np.uint8)
    _draw_ottava(ink, 300, 560, 18, **kw)
    heads = [(200, 2, 3, "NOTEHEAD_BLACK"), (350, 1, -4, "NOTEHEAD_BLACK"),
             (500, 1, -6, "NOTEHEAD_BLACK"), (700, 2, -1, "NOTEHEAD_BLACK")]
    omr = _project(scratch("omr") / f"{name}.omr", [_beamed_bar_system(heads)], ink)
    # the export's notes at those places (default-x in tenths from x=100, 1.8 px per tenth)
    bar = "".join(_pitched(step, octave, staff, duration=1).replace(
        "<note>", f'<note default-x="{round((x - 100) / 1.8)}">')
        for x, step, octave, staff in [(200, "E", 4, 2), (350, "F", 5, 1),
                                       (500, "A", 5, 1), (700, "C", 5, 2)])
    if voice is not None:
        bar = bar.replace("<voice>1</voice>", f"<voice>{voice}</voice>").replace(
            "<voice>5</voice>", f"<voice>{voice}</voice>")
    path = write(f"{name}.musicxml", _treble_grand_staff([extra + bar]))
    return cross_staff.place_ottavas(path, omr), path


def test_8va_bracket_raises_the_notes_under_it_and_is_written():
    placed, path = _ottava_case("ottava")
    assert placed == 1
    assert _pitches(path) == [["E4/2", "F6/1", "A6/1", "C5/2"]]
    shifts = [d.get("type") for d in ET.parse(path).getroot().iter("octave-shift")]
    assert shifts == ["down", "stop"]


def test_8va_reaches_a_lower_staff_voice_that_crosses_up():
    """A run beamed from the lower staff up into the bracket keeps one
    voice; numbered as a lower-staff voice (5) a reader would not shift its
    upper-staff notes, so it takes the first free upper-staff number."""
    placed, path = _ottava_case("ottava-cross", voice=5)
    assert placed == 1
    root = ET.parse(path).getroot()
    assert {n.findtext("voice") for n in root.iter("note")} == {"1"}
    assert {d.findtext("voice") for d in root.iter("direction")} == {"1"}


def test_dashed_line_without_its_8_or_its_hook_is_no_8va():
    for name, kw in (("no-eight", {"eight": False}), ("no-hook", {"hook": False})):
        placed, path = _ottava_case(name, **kw)
        assert placed == 0, name
        assert _pitches(path) == [["E4/2", "F5/1", "A5/1", "C5/2"]], name


def test_one_line_staff_is_handed_on_as_five_lines_round_the_printed_one():
    """El Cumbanchero - Bongos: everything after the engine looks for
    five-line staves. A one-line staff becomes five lines a staff space
    apart, the printed line in the middle; other staves are untouched."""
    import zipfile
    from app import audiveris_local
    omr = scratch("one-line") / "book.omr"
    sheet = ('<sheet><scale><interline min="20" main="20" max="20"/></scale><system>'
             '<one-line-staff id="1" left="280" right="2314"><lines><line thickness="1.8">'
             '<point x="280" y="541.1"/><point x="2314" y="541"/></line></lines>'
             '<barlines>2 4</barlines></one-line-staff>'
             '<staff id="2"><lines><line><point x="1" y="900"/></line></lines></staff>'
             '</system></sheet>')
    with zipfile.ZipFile(omr, "w") as z:
        z.writestr("book.xml", "<book/>")
        z.writestr("sheet#1/sheet#1.xml", sheet)
    assert audiveris_local.widen_one_line_staves(omr) == 1
    with zipfile.ZipFile(omr) as z:
        root = ET.fromstring(z.read("sheet#1/sheet#1.xml"))
        assert z.read("book.xml") == b"<book/>"
    staves = root.findall(".//staff")
    assert root.find(".//one-line-staff") is None and len(staves) == 2
    first = [float(line.find("point").get("y")) for line in staves[0].iter("line")]
    assert first == [501.1, 521.1, 541.1, 561.1, 581.1], first
    assert staves[0].get("left") == "280" and staves[0].findtext("barlines") == "2 4"
    assert len(list(staves[1].iter("line"))) == 1


def test_endings_are_numbered_by_where_they_stand():
    """Abba Gold: the bracket right after "1." read "7" or "3" depending
    on the OCR version, and a triplet's bracket read "3" became an
    ending. The one after "1." is "2."; a lone "3" is no ending."""
    from types import SimpleNamespace as NS
    from app import structure_marks as sm
    system = NS(il=20.0, x0=100, x1=2400)
    sheet = NS(index=0, systems=[system])

    def bracket(x0, x1, number, right=True):
        return {"system": 0, "x0": x0, "x1": x1, "y": 500, "left": True,
                "right": right, "number": number}

    marks = sm._ending_marks([sheet], [[bracket(300, 360, "3"),
                                       bracket(800, 1200, "1"),
                                       bracket(1205, 1500, "7", right=False)]])
    assert [(m.x, m.value) for m in marks if m.kind == sm.ENDING_START] \
        == [(800, "1"), (1205, "2")], marks


def test_misread_bracket_label_goes_where_the_bracket_stands():
    """Danzon: the small italic 8va read as "8m", "(8m)", "(80a)" stayed as
    words in the bar that carries the bracket. Other words stay."""
    from app import cross_staff
    measure = ET.fromstring(
        "<measure number='1'>"
        + "".join(f"<direction><direction-type><words>{w}</words></direction-type></direction>"
                  for w in ("8m", "(8m)", "(80a)", "8va", "15ma", "dim.", "1.", "2x", "a 2", "8"))
        + "</measure>")
    cross_staff._drop_ottava_words([measure])
    assert [w.text for w in measure.iter("words")] == ["dim.", "1.", "2x", "a 2", "8"]


def test_octave_shift_the_export_wrote_itself_is_dropped():
    """Danzon bar 112: the export wrote an "8" bracket under one note where
    the page prints none, and moved no note for it. Brackets are read from
    the ink, so the export's own go, with or without a printed one."""
    stray = ('<direction placement="below"><direction-type><octave-shift type="%s" size="8" '
             'default-y="-105"/></direction-type><staff>2</staff></direction>')
    extra = stray % "up" + stray % "stop"
    placed, path = _ottava_case("ottava-stray", extra=extra, hook=False)
    assert placed == 0
    assert not list(ET.parse(path).getroot().iter("octave-shift"))
    assert _pitches(path) == [["E4/2", "F5/1", "A5/1", "C5/2"]]
    placed, path = _ottava_case("ottava-stray-and-real", extra=extra)
    assert placed == 1
    assert [d.get("type") for d in ET.parse(path).getroot().iter("octave-shift")] == ["down", "stop"]


def test_staff_audiveris_left_empty_takes_homrs_notes_when_the_rest_agrees():
    """Tied whole-note octaves Audiveris missed under chords it read: homr's
    reading of the same bars agrees on the chords, so its bass staff goes
    in. A bar where the two disagree on the upper staff gains nothing."""
    from app import cross_staff
    upper = lambda step: _pitched(step, 4, 1, duration=16) + _pitched("C", 5, 1, 16, chord=True)
    lower = _pitched("C", 2, 2, 16) + _pitched("C", 3, 2, 16, chord=True)
    two = lambda u: u + backup(16) + lower
    head = ("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
            "</time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    aud = write("aud-staves.musicxml", score([head + two(upper("E")), upper("F"), upper("G"),
                                              upper("A"), two(upper("B"))]))
    homr = write("homr-staves.musicxml", score([head + two(upper("E")), two(upper("F")),
                                                two(upper("G")), two(upper("D")),
                                                two(upper("B"))]))
    assert cross_staff.fill_empty_staves_from_homr(aud, homr) == 4
    got = _pitches(aud)
    assert got[1] == ["F4/1", "C5/1", "C2/2", "C3/2"]
    assert got[2] == ["G4/1", "C5/1", "C2/2", "C3/2"]
    assert got[3] == ["A4/1", "C5/1"]


def test_slash_bars_take_homrs_other_staff_between_bars_that_agree():
    """A run of slash bars whose bass Audiveris missed: slashes say nothing
    of what homr read on that staff, so the run is filled from homr when
    the played bars either side of it agree. The slashes stay. A run with
    no agreeing bar after it gains nothing."""
    from app import cross_staff
    head = ("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
            "</time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    slash = ('<note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration>'
             '<voice>1</voice><type>quarter</type><notehead>slash</notehead><staff>1</staff></note>')
    bar = lambda u, l: _pitched(u, 4, 1) + backup(16) + _pitched(l, 2, 2)
    homr_under = lambda l: ('<note><rest/><duration>16</duration><voice>1</voice><staff>1</staff>'
                            '</note>' + backup(16) + _pitched(l, 2, 2))
    for name, last, filled in (("agree", "G", True), ("disagree", "A", False)):
        aud = write(f"slash-{name}.musicxml",
                    score([head + bar("E", "C"), slash * 4, slash * 4, slash * 4, bar("G", "F")]))
        homr = write(f"slash-homr-{name}.musicxml",
                     score([head + bar("E", "C"), homr_under("D"), homr_under("E"),
                            homr_under("G"), bar(last, "F")]))
        assert cross_staff.fill_empty_staves_from_homr(aud, homr) == (3 if filled else 0)
        got = _pitches(aud)
        want = [["B4/1"] * 4 + [low] for low in ("D2/2", "E2/2", "G2/2")]
        assert got[1:4] == (want if filled else [["B4/1"] * 4] * 3)


def test_bars_missing_a_hand_pair_with_homr_past_a_bar_homr_added():
    """Bars where Audiveris lost the bass agree with homr on the upper staff
    only. They are still paired with homr's bars, also when homr holds a bar
    more further up, and take its bass."""
    from app import cross_staff
    head = ("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
            "</time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    up = lambda step: _pitched(step, 4, 1)
    two = lambda u, l: up(u) + backup(16) + _pitched(l, 2, 2)
    aud = write("pair-aud.musicxml",
                score([head + two("E", "C"), two("D", "D"), up("F"), up("G"), two("B", "G")]))
    homr = write("pair-homr.musicxml",
                 score([head + two("E", "C"), two("C", "A"), two("D", "D"), two("F", "E"),
                        two("G", "F"), two("B", "G")]))
    assert cross_staff.fill_empty_staves_from_homr(aud, homr) == 2
    got = _pitches(aud)
    assert got[2:4] == [["F4/1", "E2/2"], ["G4/1", "F2/2"]]


def test_staff_read_in_part_takes_homrs_full_reading():
    """A bass staff where Audiveris read one half note of a 4/4 bar: the
    staff stops short of the bar, so homr's two half notes replace it when
    the bars either side agree. A staff that fills its bar is left alone."""
    from app import cross_staff
    head = ("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
            "</time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    two = lambda u, l: _pitched(u, 4, 1) + backup(16) + _pitched(l, 2, 2)
    halves = _pitched("F", 4, 1) + backup(16) + _pitched("C", 2, 2, 8) + _pitched("D", 2, 2, 8)
    short = _pitched("F", 4, 1) + backup(16) + _pitched("C", 2, 2, 8)
    whole = two("F", "A")
    for name, ours, want in (("short", short, ["F4/1", "C2/2", "D2/2"]),
                             ("whole", whole, ["F4/1", "A2/2"])):
        aud = write(f"part-read-{name}.musicxml",
                    score([head + two("E", "C"), ours, two("G", "E")]))
        homr = write(f"part-read-homr-{name}.musicxml",
                     score([head + two("E", "C"), halves, two("G", "E")]))
        cross_staff.fill_empty_staves_from_homr(aud, homr)
        assert _pitches(aud)[1] == want


def test_lost_bar_takes_homrs_reading_when_both_neighbours_agree():
    """A bar the export lost (a "?" bar of silence put back) takes homr's
    reading of it, both staves, when the bars around it agree between the
    engines. homr's slur into the bar on the same chord becomes a tie on
    both sides. With a neighbour that disagrees, the "?" stays."""
    from app import cross_staff
    from app.grand_staff import _filler
    head = ("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
            "</time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    slur = lambda kind: f'<notations><slur type="{kind}" number="1"/></notations></note>'
    bar = lambda u, l: _pitched(u, 4, 1) + backup(16) + _pitched(l, 2, 2)
    homr_lost = (_pitched("E", 4, 1).replace("</note>", slur("stop"))
                 + _pitched("G", 4, 1, chord=True) + backup(16) + _pitched("C", 2, 2))
    homr_before = (_pitched("E", 4, 1).replace("</note>", slur("start"))
                   + _pitched("G", 4, 1, chord=True) + backup(16) + _pitched("D", 2, 2))
    filler = ET.tostring(_filler(16, 2), encoding="unicode")
    filler = filler[filler.index(">") + 1:filler.rindex("</measure>")]
    ours_before = _pitched("E", 4, 1) + _pitched("G", 4, 1, chord=True) + backup(16) + \
        _pitched("D", 2, 2)
    for name, after_upper, filled in (("agree", "A", True), ("disagree", "B", False)):
        aud = write(f"lost-{name}.musicxml", score([head + ours_before, filler, bar("A", "F")]))
        homr = write(f"lost-homr-{name}.musicxml",
                     score([head + homr_before, homr_lost, bar(after_upper, "F")]))
        count = cross_staff.fill_lost_bars_from_homr(aud, homr)
        root = ET.parse(aud).getroot()
        lost = root.find("part").findall("measure")[1]
        marks = [(w.text or "").strip() for w in lost.iter("words")]
        if not filled:
            assert count == 0 and marks == ["?"], name
            continue
        assert count == 3 and marks == [], name
        assert _pitches(aud)[1] == ["E4/1", "G4/1", "C2/2"]
        first = root.find("part").findall("measure")[0]
        ties = lambda m: [[t.get("type") for t in n.findall("tie")]
                          for n in m.findall("note") if n.findtext("staff") == "1"]
        assert ties(first) == [["start"], ["start"]]
        assert ties(lost) == [["stop"], ["stop"]]


def test_8vb_brackets_under_the_bass_staff_are_found():
    """Danzon page 9, second line: "(8vb)" continued from the line above
    and closed by a hook turned up, then a second "8vb" bracket. Both are
    found under the bottom staff, and none above the top one."""
    import io
    import zipfile
    import numpy as np
    from PIL import Image
    from app import cross_staff
    omr = next((replay.RESULTS / "convert" / "Danzón Nº 2 - Piano").glob("*.omr"))
    with zipfile.ZipFile(omr) as z:
        root = ET.fromstring(z.read("sheet#7/sheet#7.xml"))
        ink = np.asarray(Image.open(io.BytesIO(z.read("sheet#7/BINARY.png"))).convert("L")) < 128
    il = float(root.find("scale/interline").get("main"))
    ps = cross_staff._ProjectSystem("sheet#7", list(root.iter("system"))[1], il)
    low = cross_staff.find_ottavas(ink, ps, below=True)
    assert len(low) == 2 and low[0][1] < low[1][0], low
    assert cross_staff.find_ottavas(ink, ps) == []


def test_open_shift_on_one_staff_does_not_take_the_other_staffs_stop():
    """Danzon bar 229: an 8vb bracket under the bass staff, and inside it
    an "8va" the engine opened over the treble staff and never closed. The
    open one goes; the bracket keeps its start and its stop."""
    from app import postprocess
    shift = lambda kind, staff: ('<direction><direction-type><octave-shift type="%s" size="8"/>'
                                 "</direction-type><staff>%s</staff></direction>" % (kind, staff))
    low = _pitched("C", 2, 2)
    path = write("shifts.musicxml", score([
        "<attributes><divisions>4</divisions><staves>2</staves></attributes>"
        + shift("up", 2) + low, shift("down", 1) + low, low + shift("stop", 2)]))
    tree = ET.parse(path)
    postprocess._drop_renderer_traps(tree)
    kept = [(s.get("type"), d.findtext("staff")) for d in tree.getroot().iter("direction")
            for s in d.iter("octave-shift")]
    assert kept == [("up", "2"), ("stop", "2")], kept
    # and each is numbered by its staff, whatever number it came with
    assert {s.get("number") for s in tree.getroot().iter("octave-shift")} == {"2"}


def test_loose_slur_ends_are_dropped():
    """Danzon: a slur end the engine wrote with no beginning. The app's
    renderer joined it to the next beginning, twenty bars on. Loose ends
    and beginnings go; whole slurs stay, also where one note ends a slur
    and begins the next."""
    from app import postprocess
    slurred = lambda *kinds: note(1).replace("</note>", "<notations>" + "".join(
        '<slur type="%s" number="1"/>' % k for k in kinds) + "</notations></note>")
    path = write("loose-slurs.musicxml", score([
        one_attributes(1, 4, 4) + slurred("stop") + slurred("start") + slurred("start", "stop")
        + slurred("stop"), slurred("start") + note(3)]))
    tree = ET.parse(path)
    postprocess._drop_renderer_traps(tree)
    kinds = [[s.get("type") for s in n.iter("slur")] for n in tree.getroot().iter("note")]
    assert kinds == [[], ["start"], ["start", "stop"], ["stop"], [], []], kinds
    assert all(len(x) for x in tree.getroot().iter("notations"))


def test_tie_written_twice_on_a_note_is_written_once():
    """Danzon bar 139: two tie starts on one note, two stops on the next."""
    from app import postprocess
    tied = lambda kind: note(1).replace("</note>", ('<tie type="%s"/>' * 2 + "<notations>"
                                        + '<tied type="%s"/>' * 2 + "</notations></note>") % ((kind,) * 4))
    both = note(1).replace("</note>", '<tie type="stop"/><tie type="start"/></note>')
    path = write("double-tie.musicxml", score([
        one_attributes(1, 4, 4) + tied("start") + tied("stop") + both + note(1)]))
    tree = ET.parse(path)
    postprocess._drop_renderer_traps(tree)
    notes = tree.getroot().find("part/measure").findall("note")
    assert [[t.get("type") for t in n.findall("tie")] for n in notes] == [
        ["start"], ["stop"], ["stop", "start"], []]
    assert [len(n.findall("notations/tied")) for n in notes] == [1, 1, 0, 0]


def test_half_of_a_two_note_tremolo_is_dropped():
    """Beethoven quartet parts: a tremolo start with no stop after it, or a
    stop alone. The app's renderer refuses to draw the notes. A start
    followed by its stop stays."""
    from app import postprocess
    trem = lambda kind: note(1).replace("</note>", '<notations><ornaments><tremolo type="%s">3'
                                        "</tremolo></ornaments></notations></note>" % kind)
    path = write("half-tremolo.musicxml", score([
        one_attributes(1, 4, 4) + trem("start") + trem("stop") + trem("start") + note(1),
        trem("stop") + note(3)]))
    tree = ET.parse(path)
    postprocess._drop_renderer_traps(tree)
    kinds = [[t.get("type") for t in n.iter("tremolo")] for n in tree.getroot().iter("note")]
    assert kinds == [["start"], ["stop"], [], [], [], []], kinds
    assert all(len(x) for x in tree.getroot().iter("notations"))


def test_note_stacked_on_a_rest_takes_the_rests_place():
    """Aznavour Percussion 1 bar 2: a rest of the upper voice printed over
    a bass-drum note, written by the engine as a chord on the rest. The
    app's renderer crashes on that. The note stays, the rest goes, and a
    real chord after it is left alone."""
    from app import postprocess
    path = write("rest-chord.musicxml", score([
        one_attributes(1, 4, 4) + note(1, None) + note(1, "F", chord=True)
        + note(1, "C") + note(1, "E", chord=True) + note(2, None)]))
    tree = ET.parse(path)
    postprocess._drop_renderer_traps(tree)
    notes = tree.getroot().find("part/measure").findall("note")
    assert [(n.findtext("pitch/step"), n.find("chord") is not None, n.findtext("duration"))
            for n in notes] == [("F", False, "1"), ("C", False, "1"), ("E", True, "1"),
                                (None, False, "2")]


def test_clef_change_the_export_missed_is_taken_from_homr():
    """Shem Tov bars 115-116: the right hand goes to the bass clef for two
    bars. Audiveris misses the small clef and pitches both bars in treble;
    homr reads it. The notes stand on the same lines in both readings, so
    the clef is written, the notes take their bass-clef pitches, and the
    treble clef comes back after. Where the notes do not stand on the same
    lines nothing is changed."""
    from app import cross_staff
    head = lambda sign, line: (
        "<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
        "</time><staves>2</staves>"
        f'<clef number="1"><sign>{sign}</sign><line>{line}</line></clef>'
        '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    clef = lambda sign, line: (f'<attributes><clef number="1"><sign>{sign}</sign>'
                               f"<line>{line}</line></clef></attributes>")
    low = backup(16) + _pitched("C", 2, 2)
    rest = ("<note><rest><display-step>B</display-step><display-octave>4</display-octave>"
            "</rest><duration>4</duration><voice>1</voice><staff>1</staff></note>")
    two = lambda a, b, o: _pitched(a, o, 1, 6) + _pitched(b, o, 1, 6) + rest + low
    plain = _pitched("E", 4, 1) + low
    # treble G4 B4 stand where bass B2 D3 stand: the second and third lines
    for name, ours, taken in (("same-lines", two("G", "B", 4), True),
                              ("other-lines", two("A", "C", 4), False)):
        aud = write(f"clef-{name}.musicxml",
                    score([head("G", 2) + plain, ours, ours, plain]))
        homr = write(f"clef-homr-{name}.musicxml",
                     score([head("G", 2) + plain,
                            clef("F", 4) + _pitched("B", 2, 1, 6) + _pitched("D", 3, 1, 6)
                            + rest + low,
                            _pitched("B", 2, 1, 6) + _pitched("D", 3, 1, 6) + rest + low,
                            clef("G", 2) + plain]))
        count = cross_staff.take_clef_changes_from_homr(aud, homr)
        bars = ET.parse(aud).getroot().find("part").findall("measure")
        signs = [[c.findtext("sign") for c in b.iter("clef") if c.get("number") == "1"]
                 for b in bars]
        upper = [[x for x in bar if x.endswith("/1")] for bar in _pitches(aud)]
        if not taken:
            assert count == 0 and signs == [["G"], [], [], []], name
            continue
        assert count == 1
        assert signs == [["G"], ["F"], [], ["G"]], signs
        assert upper == [["E4/1"], ["B2/1", "D3/1"], ["B2/1", "D3/1"], ["E4/1"]], upper
        # a rest keeps its height: the middle line is B4 in treble, D3 in bass
        moved = bars[1].find("note/rest")
        assert (moved.findtext("display-step"), moved.findtext("display-octave")) == ("D", "3")


def test_metronome_mark_is_not_written_twice_one_bar_apart():
    """Danzon bar 280, "Con fuoco q = 172": the reader that knows only
    where the number stands puts the mark over 281, the reader that sees
    the note glyph over 280. One mark is printed, so one is written, on
    the bar the glyph stands over. A mark of another speed next door stays."""
    from app import fix_hbars, page_words
    mark = lambda bpm: ('<direction placement="above"><direction-type><metronome>'
                        f'<beat-unit>quarter</beat-unit><per-minute>{bpm}</per-minute>'
                        f'</metronome></direction-type><sound tempo="{bpm}"/></direction>')
    rest = '<note><rest measure="yes"/><duration>4</duration></note>'
    head = "<attributes><divisions>1</divisions></attributes>"
    real = fix_hbars._locate_marks
    fix_hbars._locate_marks = lambda omr, hbars, marks, **kw: [(2, m[3]) for m in marks]
    try:
        for name, old, kept in (("same", 172, [[], ["172"], []]),
                                ("other", 120, [[], ["172"], ["120"]])):
            path = write(f"metronome-{name}.musicxml",
                         score([head + rest, rest, mark(old) + rest]))
            placed = page_words.place_metronomes(
                Path("none.omr"), path, [], marks=[(0, 0, 0, (172, "quarter", False, None))])
            assert placed == 1
            bars = ET.parse(path).getroot().find("part").findall("measure")
            assert [[e.text for e in b.iter("per-minute")] for b in bars] == kept, name
    finally:
        fix_hbars._locate_marks = real


def test_unread_bars_of_a_single_staff_take_homrs_reading():
    """Abba Viola, bars 91-94: four whole notes. Audiveris writes three
    bars with nothing in them and loses the fourth (a "?" bar put back).
    homr reads all four; the run is filled when the bars either side agree,
    and a tie homr carries into the run is closed on our note. Where the
    bar after the run disagrees nothing is written."""
    from app import cross_staff
    from app.grand_staff import _filler
    head = ("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
            '</time><clef><sign>C</sign><line>3</line></clef></attributes>')
    tied = lambda kind: (f'<tie type="{kind}"/><voice>1</voice>', "<voice>1</voice>")
    note = lambda step: _pitched(step, 4, 1)
    rest = ('<note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>')
    filler = ET.tostring(_filler(16, 1), encoding="unicode")
    filler = filler[filler.index(">") + 1:filler.rindex("</measure>")]
    for name, after, filled in (("agree", "E", True), ("disagree", "G", False)):
        aud = write(f"unread-{name}.musicxml",
                    score([head + rest, filler, "", "", note("E"), note("F")]))
        homr_bars = [head + rest, note("D"), note("C"),
                     note("B").replace(*reversed(tied("start"))),
                     note(after), note("F")]
        homr = write(f"unread-homr-{name}.musicxml", score(homr_bars))
        count = cross_staff.fill_unread_run_from_homr(aud, homr)
        got = _pitches(aud)
        if not filled:
            assert count == 0 and got[1:4] == [[], [], []], name
            continue
        assert count == 3, count
        assert got[1:4] == [["D4/1"], ["C4/1"], ["B4/1"]], got
        bars = ET.parse(aud).getroot().find("part").findall("measure")
        assert not any((w.text or "") == "?" for w in bars[1].iter("words"))
        # the tie homr starts on the B has no B after it: taken off
        assert not bars[3].findall("note/tie")


def _ledger_dot_case(name: str, real_dot: bool):
    """One lower-staff head on a ledger line above its staff, its ledger
    sticking out right of it, read by Audiveris as dotted."""
    import numpy as np
    from app import cross_staff
    ink = np.full((400, 1000), 255, np.uint8)
    # staff 2 top line at y=250: a head on the first ledger above, y=232
    ink[229:236, 395:445] = 0          # ledger, running out past the head
    ink[224:241, 400:424] = 0          # head
    if real_dot:
        ink[242:248, 432:438] = 0      # a printed dot, in the space below
    dot = ('<augmentation-dot staff="2" id="900"><bounds x="425" y="229" w="7" h="7"/>'
           '</augmentation-dot>')
    system = _beamed_bar_system([(400, 2, -6, "NOTEHEAD_BLACK"), (600, 2, -1, "NOTEHEAD_BLACK")],
                                extra=dot)
    system = system.replace("<bounds x=\"400\" y=\"100\" w=\"24\" h=\"20\"/>",
                            "<bounds x=\"400\" y=\"224\" w=\"24\" h=\"17\"/>")
    system = system.replace("</relations>",
                            '<relation source="900" target="1000"><augmentation/></relation>'
                            "</relations>")
    omr = _project(scratch("omr") / f"{name}.omr", [system], ink)
    dotted = ('<note default-x="167"><pitch><step>A</step><octave>5</octave></pitch>'
              '<duration>3</duration><voice>5</voice><type>16th</type><dot/>'
              '<staff>2</staff></note>')
    plain = ('<note default-x="278"><pitch><step>C</step><octave>5</octave></pitch>'
             '<duration>2</duration><voice>5</voice><type>16th</type><staff>2</staff></note>')
    upper = _pitched("C", 5, 1, duration=5)
    path = write(f"{name}.musicxml", _treble_grand_staff([upper + backup(5) + dotted + plain]))
    return cross_staff.drop_ledger_dots(path, omr), path


def test_dot_read_in_a_ledger_line_end_is_taken_off():
    """A head on a ledger line whose ledger sticks out right of it: the
    stub, on a line row and joined to the head by solid ink, was read as an
    augmentation dot. It goes, with its share of the note's time."""
    changed, path = _ledger_dot_case("ledger-dot", real_dot=False)
    assert changed == 1
    notes = [n for n in ET.parse(path).getroot().iter("note") if n.findtext("staff") == "2"]
    assert [n.find("dot") is None for n in notes] == [True, True]
    assert [n.findtext("duration") for n in notes] == ["2", "2"]


def test_ledger_stub_next_to_a_printed_dot_keeps_the_dot():
    changed, path = _ledger_dot_case("ledger-dot-real", real_dot=True)
    assert changed == 0
    notes = [n for n in ET.parse(path).getroot().iter("note") if n.findtext("staff") == "2"]
    assert notes[0].find("dot") is not None


def test_bar_the_export_cut_short_is_rewritten_from_the_project():
    """Audiveris exported the first notes of a beamed run that runs past
    the meter and dropped the rest; the project holds every head. The bar
    is rewritten when the export's notes are the project's first ones; an
    export that disagrees with the project is left alone."""
    from app import cross_staff
    heads = [(200, 2, 3, "NOTEHEAD_BLACK"), (400, 2, -1, "NOTEHEAD_BLACK"),
             (600, 1, -2, "NOTEHEAD_BLACK"), (800, 1, -5, "NOTEHEAD_BLACK")]
    omr = _project(scratch("omr") / "cut.omr", [_beamed_bar_system(heads)])
    for name, second, written in (("prefix", "C", 4), ("other", "D", 0)):
        cut = _pitched("F", 4, 2, duration=1) + _pitched(second, 5, 2, duration=1)
        path = write(f"cut-{name}.musicxml", _treble_grand_staff([cut]))
        assert cross_staff.write_empty_bars_from_project(path, omr) == written, name
        if written:
            assert _pitches(path) == [["F4/2", "C5/2", "D5/1", "G5/1"]]


def test_8va_run_ending_on_a_held_lower_note_still_reaches_the_bracket():
    """A run beamed from the lower staff into an 8va, ending on a lower-
    staff note held under the next bracket (a chord over it): the run is
    renumbered as an upper-staff voice up to that note, which keeps its
    voice."""
    from app import cross_staff
    import numpy as np
    measure = ET.fromstring(
        "<measure>"
        + "".join(f'<note default-x="{x}"><pitch><step>C</step><octave>5</octave></pitch>'
                  f"<duration>1</duration><voice>5</voice><staff>{st}</staff></note>"
                  for x, st in ((10, 2), (60, 1), (110, 2), (300, 2)))
        + "</measure>")
    # tenth = 1.8 px, left = 0: brackets over x 90-130 px and 520-560 px
    cross_staff._upper_voice_for_cross_staff_runs(measure, 0, 1.8, [(90, 130), (520, 560)], 18)
    assert [n.findtext("voice") for n in measure.findall("note")] == ["1", "1", "1", "5"]


def test_homr_slur_between_copied_whole_notes_becomes_a_tie():
    from app import cross_staff
    upper = lambda step: _pitched(step, 4, 1, duration=16)
    slurred = lambda kind: (f'<note><pitch><step>C</step><octave>2</octave></pitch>'
                            f'<duration>16</duration><voice>5</voice><type>whole</type>'
                            f'<staff>2</staff><notations><slur type="{kind}" number="1"/>'
                            f'</notations></note>')
    head = ("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type>"
            "</time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    aud = write("aud-tie.musicxml", score([head + upper("E"), upper("F")]))
    homr = write("homr-tie.musicxml", score([head + upper("E") + backup(16) + slurred("start"),
                                              upper("F") + backup(16) + slurred("stop")]))
    assert cross_staff.fill_empty_staves_from_homr(aud, homr) == 2
    root = ET.parse(aud).getroot()
    lows = [n for n in root.iter("note") if n.findtext("staff") == "2"]
    assert [[t.get("type") for t in n.findall("tie")] for n in lows] == [["start"], ["stop"]]
    assert not list(root.iter("slur"))

# Grand staff: bars and keys at a system's end, meters printed on the page
# --------------------------------------------------------------------------- #

def _grand_bar(duration: int, step: str | None = "C", key: str = "",
               new_system: bool = False) -> str:
    """A two-staff measure: one note (or rest) per staff."""
    head = '<print new-system="yes"/>' if new_system else ""
    body = (f"<note>{'<rest/>' if step is None else f'<pitch><step>{step}</step><octave>4</octave></pitch>'}"
            f"<duration>{duration}</duration><voice>1</voice><staff>1</staff></note>"
            f"<backup><duration>{duration}</duration></backup>"
            f"<note>{'<rest/>' if step is None else '<pitch><step>C</step><octave>3</octave></pitch>'}"
            f"<duration>{duration}</duration><voice>5</voice><staff>2</staff></note>")
    return head + key + body


def _grand_attributes(fifths: int = -1) -> str:
    return (f"<attributes><divisions>1</divisions><key><fifths>{fifths}</fifths></key>"
            f"<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>"
            f"</attributes>")


def _system(stacks: list[tuple[float, float, str | None]], headers=(None, None),
            courtesy=None) -> dict:
    return {"sheet": "sheet#1", "index": 0, "interline": 20.0, "stacks": stacks,
            "header_keys": list(headers), "courtesy": courtesy}


def test_system_end_bar_lost_is_put_back_and_courtesy_key_is_no_bar():
    """Shem Tov Levi, page 1. Line 1 ends with tied whole-note chords after
    the last barline but one: Audiveris found no heads there and marked the
    stack CAUTIONARY, so the export lost the bar; the page map counts it (a
    barline closes it). Line 2 ends with a courtesy key of three sharps that
    Audiveris cut off as a narrow stack of its own, one sharp read as a note:
    the page map counts no bar there, so the measure goes. A stack marked
    CAUTIONARY that the page map does not count stays as it was."""
    from app import grand_staff

    part_xml = score([
        _grand_attributes() + _grand_bar(4), _grand_bar(4), _grand_bar(4),
        _grand_bar(4, new_system=True), _grand_bar(4),
        '<attributes><key number="2"><fifths>3</fifths></key></attributes>'
        + _grand_bar(1, "G"),
        _grand_bar(4, new_system=True), _grand_bar(4)])
    systems = [
        _system([(0, 400, None), (400, 800, None), (800, 1200, None),
                 (1200, 1500, "CAUTIONARY")]),
        _system([(0, 500, None), (500, 1000, None), (1000, 1090, None)]),
        _system([(0, 600, None), (600, 1200, None), (1200, 1250, "CAUTIONARY")]),
    ]
    printed = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 7: 1, 8: 1}
    part = ET.fromstring(part_xml).find("part")
    assert grand_staff.fit_system_ends(part, systems, printed) == (1, 1)
    measures = part.findall("measure")
    assert len(measures) == 8
    filler = measures[3]
    assert [w.text for w in filler.iter("words")] == ["?"]
    assert [(n.findtext("staff"), n.findtext("duration")) for n in filler.findall("note")] \
        == [("1", "4"), ("2", "4")]
    assert measures[4].find("print") is not None, "line 2 still starts a system"
    assert all(m.findtext("note/pitch/step") != "G" for m in measures)

    # not the export's shape (a line one measure short): nothing is touched
    other = ET.fromstring(part_xml).find("part")
    other.remove(other.findall("measure")[1])
    assert grand_staff.fit_system_ends(other, systems, printed) == (0, 0)


def test_key_at_a_system_start_is_the_one_its_header_prints():
    """The key change to three sharps was given to the lower staff only;
    every system reprints its key on every staff, so the next system's
    header puts the upper staff right. A cancel to no sharps or flats that
    Audiveris did not export comes from the courtesy announced at the line
    before, and holds while the headers print no key."""
    from app import grand_staff

    part_xml = score([
        _grand_attributes(-1) + _grand_bar(4),
        '<attributes><key number="2"><fifths>3</fifths></key></attributes>' + _grand_bar(4),
        _grand_bar(4, new_system=True), _grand_bar(4),
        _grand_bar(4, new_system=True), _grand_bar(4, new_system=True)])
    systems = [_system([], (-1, -1)), _system([], (3, 3), courtesy=0),
               _system([], (None, None)), _system([], (None, None))]
    part = ET.fromstring(part_xml).find("part")
    assert grand_staff.fit_keys(part, systems) == 2
    measures = part.findall("measure")
    assert [k.findtext("fifths") for k in measures[2].iter("key")] == ["3"]
    assert measures[2].find("attributes/key").get("number") is None, "one key, both staves"
    assert [k.findtext("fifths") for k in measures[4].iter("key")] == ["0"]
    assert not list(measures[5].iter("key")), "already in force, written once"

    # a header with no key and nothing announced: left as the export has it
    quiet_systems = [_system([], (-1, -1)), _system([], (3, 3)),
                     _system([], (None, None)), _system([], (None, None))]
    part = ET.fromstring(part_xml).find("part")
    grand_staff.fit_keys(part, quiet_systems)
    assert not list(part.findall("measure")[4].iter("key"))


def test_meter_read_off_the_page_must_fit_the_bars():
    """Shem Tov Levi, pages 5-6: Audiveris exports only 4/4 and 3/4, the
    page prints 2/4, 7/8 and 6/8 on both staves. tesseract reads this
    font's 7 as 1, so the bars decide among the digits read; a digit the
    bars contradict means no change, and the digits alone count only when
    every staff reads the same."""
    from fractions import Fraction as F
    from app import grand_staff

    seven_eight = [({1}, set()), ({7}, {8})]
    assert grand_staff._meter([F(7, 8), F(7, 8), F(9, 8)], seven_eight) == (7, 8)
    assert grand_staff._meter([F(1, 2)], [({2}, {4}), ({2}, {4})]) == (2, 4)
    # the bars say 4/4 where a 3 is read on both staves: no answer from the
    # bars, and the digits alone agree, so the page's 3/4 is written
    assert grand_staff._meter([F(1)], [({3}, {4}), ({3}, {4})]) == (3, 4)
    # one staff only, or a 1 that may be a 7: never from digits alone
    assert grand_staff._meter([F(1)], [({3}, {4})]) is None
    assert grand_staff._meter([F(5, 4)], [({1}, {8}), ({1}, {8})]) is None
    # a 6 over an unread digit, bars too garbled to confirm: nothing
    assert grand_staff._meter([F(9, 8)], [({6}, set()), ({6}, set())]) is None
    # two meters equally held by the bars: no answer
    assert grand_staff._meter([F(3, 4), F(6, 8) * 2], [({3, 6}, set()), ({3, 6}, set())]) \
        in (None, (6, 8), (3, 4))


def test_time_signature_ink_is_found_where_both_digits_fill_the_staff():
    """A time signature's two digits fill the staff top to bottom, centred
    over each other right after a barline; a notehead or an accidental does
    not. The digits may touch at the middle line."""
    import cv2
    import numpy as np
    from app import grand_staff

    il, top = 18, 100
    lines = [top + il * k for k in range(5)]
    page = np.zeros((260, 400), np.uint8)
    for y in lines:
        page[y, :] = 1
    page[top:top + 4 * il + 1, 50:53] = 1                   # barline
    cv2.putText(page, "3", (60, top + 2 * il - 2), cv2.FONT_HERSHEY_SIMPLEX, 1.75, 1, 4)
    cv2.putText(page, "4", (60, top + 4 * il - 2), cv2.FONT_HERSHEY_SIMPLEX, 1.75, 1, 4)
    cv2.circle(page, (230, top + 2 * il), 8, 1, -1)          # a notehead
    page[top:top + 4 * il + 1, 200:203] = 1                  # barline before it
    ink = page.astype(bool)
    found = grand_staff._signature_at(ink, 52, lines, il)
    assert found is not None
    upper, lower = found
    assert upper.shape[0] >= 1.4 * il and lower.shape[0] >= 1.4 * il
    assert grand_staff._signature_at(ink, 203, lines, il) is None


def test_unread_signature_digit_takes_the_reading_of_its_look_alikes():
    """tesseract reads one print of a digit and not another of the same
    shape: the unread one takes the reading the look-alikes agree on. A
    glyph that looks like nothing read stays unread."""
    import cv2
    import numpy as np
    from app import grand_staff

    def glyph(text: str, thick: int = 3):
        img = np.zeros((40, 26), np.uint8)
        cv2.putText(img, text, (1, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 1, thick)
        return img.astype(bool)

    eight, six = glyph("8"), glyph("6")
    reads = iter([{6}, {8}, {6}, set()])
    real = grand_staff._ocr_digit
    grand_staff._ocr_digit = lambda blob: set(next(reads))
    try:
        found = grand_staff._read_signatures(
            [[[(six, eight, (0, 25))], [(six.copy(), eight.copy(), (0, 25))]]])
    finally:
        grand_staff._ocr_digit = real
    assert found == [[[({6}, {8})], [({6}, {8})]]]
    assert not grand_staff._same_digit(six, eight)


def test_divisions_of_zero_keep_the_divisions_before_them():
    """Audiveris writes <divisions>0 on a page it read no rhythm in (Arik
    Einstein, page 4). The bar lengths after it are still measured."""
    from app import grand_staff
    bars = ET.fromstring(
        "<part><measure><attributes><divisions>4</divisions></attributes></measure>"
        "<measure><attributes><divisions>0</divisions></attributes></measure></part>")
    assert grand_staff._meters_in_force(bars.findall("measure")) == [(4, 4, 4), (4, 4, 4)]


def test_engraved_digit_is_read_by_its_shape():
    """A music font's 6 reads as a 5 or as nothing in tesseract. A digit
    that matches an engraved font's digit closely is that digit; a note
    head or a percussion clef matches none."""
    import numpy as np
    from app import grand_staff
    from app.time_digit_shapes import SHAPES

    def shape(hexed):
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(hexed), np.uint8))
        return np.kron(bits.reshape(24, 16), np.ones((3, 3), np.uint8)).astype(bool)

    for digit, hexed in SHAPES:
        assert grand_staff._font_digit(shape(hexed))[0] == (None if digit < 2 else digit)
    head = np.zeros((72, 48), bool)
    head[40:72, 0:40] = True
    assert grand_staff._font_digit(head) == (None, False)
    clef = np.zeros((72, 48), bool)
    clef[:, 0:12] = clef[:, 36:48] = True
    assert grand_staff._font_digit(clef) == (None, False)


def test_signatures_on_a_tilted_page_are_found_and_read():
    """Danzon page 1, last line: 4/4, then 6/8, then 4/4 before a rest of
    11. The scan leans, so the staff lines stand lower at the margin than
    under the signatures, and the 6 is cut by a staff line. Each one is
    found on both staves and read."""
    from app import grand_staff

    omr = next((replay.RESULTS / "convert" / "Danzón Nº 2 - Piano").glob("*.omr"))
    line = grand_staff.time_signatures_on_page(omr)[4]
    assert line[0] == [({4}, {4}), ({4}, {4})], line[0]
    assert line[1] == [({6}, {8}), ({6}, {8})], line[1]
    assert line[2] == [({4}, {4}), ({4}, {4})], line[2]
    assert line[3] is None
    # page 8: a 9 over 8 at bar 278; only a 0 comes close to the 9
    nine = grand_staff.time_signatures_on_page(omr)[43][1]
    assert nine == [({9}, {8}), ({9}, {8})], nine


def test_heads_read_in_a_time_signature_are_taken_out():
    """A mid-piece 6/8 Audiveris did not recognise: it read the digits'
    loops as a half-note chord at the bar's start. The chord inside the
    signature's columns goes, with its time; a note after it stays."""
    from app import grand_staff
    m = ET.fromstring(
        "<measure>"
        '<note default-x="5"><pitch><step>D</step><octave>4</octave></pitch>'
        "<duration>8</duration><voice>1</voice><type>half</type><staff>1</staff></note>"
        '<note default-x="5"><chord/><pitch><step>G</step><octave>4</octave></pitch>'
        "<duration>8</duration><voice>1</voice><type>half</type><staff>1</staff></note>"
        '<note default-x="60"><pitch><step>C</step><octave>5</octave></pitch>'
        "<duration>6</duration><voice>1</voice><type>quarter</type><dot/><staff>1</staff></note>"
        "<backup><duration>14</duration></backup>"
        '<note default-x="60"><pitch><step>C</step><octave>3</octave></pitch>'
        "<duration>6</duration><voice>5</voice><type>quarter</type><dot/><staff>2</staff></note>"
        "</measure>")
    # interline 20 px: default-x 5 = 10 px from the bar's left; digits at 5-30 px
    assert grand_staff._drop_heads_in(m, 0.0, [(5.0, 30.0), (5.0, 30.0)], 20.0) == 2
    assert [n.findtext("pitch/step") for n in m.findall("note")] == ["C", "C"]
    assert m.find("backup/duration").text == "6"


def test_whole_bar_rest_written_twice_by_a_simile_bar_is_written_once():
    """Audiveris writes the upper staff's whole-bar rest twice around the
    <measure-repeat> of a lower-staff simile: the second one goes."""
    from app import grand_staff
    rest = ('<note><rest measure="yes"/><duration>4</duration><voice>1</voice>'
            '<staff>1</staff></note>')
    simile = ('<attributes><measure-style><measure-repeat type="start" slashes="1"/>'
              '</measure-style></attributes>')
    lower = _pitched("C", 3, 2, duration=4)
    path = write("simile-rests.musicxml", score([
        _grand_attributes() + rest + simile + rest + backup(4) + lower,
        rest + backup(4) + rest.replace("<staff>1", "<staff>2")]))
    assert grand_staff.drop_doubled_bar_rests(path) == 1
    bars = ET.parse(path).getroot().find("part").findall("measure")
    assert len(bars[0].findall("note")) == 2
    assert bars[0].find("attributes/measure-style") is not None
    assert len(bars[1].findall("note")) == 2


def test_repeat_bar_run_in_a_grand_staff_is_written_out():
    """A run of one-bar repeat signs on the bass staff of a piano part. The
    app's viewer squeezes such a run into a strip, so the signs go and the
    notes the export wrote under them stay; a bar it left empty takes the
    bar before. A part with one staff keeps its signs."""
    from app import grand_staff
    rest = ('<note><rest measure="yes"/><duration>4</duration><voice>1</voice>'
            '<staff>1</staff></note>')
    start = ('<attributes><measure-style><measure-repeat type="start" slashes="1"/>'
             '</measure-style></attributes>')
    stop = ('<attributes><measure-style><measure-repeat type="stop"/>'
            '</measure-style></attributes>')
    lower = backup(4) + _pitched("C", 3, 2, duration=4)
    path = write("simile-staff.musicxml", score([
        _grand_attributes() + rest + lower, rest + start + lower, rest,
        stop + rest + lower]))
    assert grand_staff.write_out_repeat_bars(path) == 1
    root = ET.parse(path).getroot()
    assert not list(root.iter("measure-repeat"))
    bars = root.find("part").findall("measure")
    assert [[n.findtext("pitch/step") for n in m.findall("note") if n.find("rest") is None]
            for m in bars] == [["C"]] * 4
    assert bars[0].find("attributes/staves") is not None
    assert grand_staff.write_out_repeat_bars(path) == 0

    one = note(4)
    path = write("simile-one-staff.musicxml", score([
        one_attributes(1, 4, 4) + one, start + one, one, stop + one]))
    assert grand_staff.write_out_repeat_bars(path) == 0
    assert len(list(ET.parse(path).getroot().iter("measure-repeat"))) == 2


def test_silent_bars_after_a_multirest_stay_at_the_end_of_the_run():
    """Shem Tov Levi bar 101: a rest of 5, then a bar with "rit." and a
    bar with a fermata, both rests. The export holds the rest as one
    marked bar followed by the two silent bars; the rest is expanded to 5
    in front of them, not by eating them (which numbered the next line a
    bar late)."""
    from app import fix_hbars

    xml = score([homr_attributes(4, 4, 4) + note(16), _marked(1, _rest_bar()),
                 _rest_bar(), _rest_bar(), note(16)])
    path = write("rest_then_silent.musicxml", xml)
    quiet(fix_hbars.reconcile, path, [{"stack": 1, "count": 5, "read": True}],
          [1, 2, 7, 8, 9], stack_sounds=[True, False, False, False, True])
    assert len(_bars(path)) == 9, len(_bars(path))
    assert _marks(path) == [(1, 5)]
    # a multirest printed right after is a rest of its own, never these
    # bars (Adele Trombone 1: rests of 3 and 3 side by side)
    assert fix_hbars._plain_silence_after(1, {1: 3, 2: 3}, [True, False, False, True]) == 0
    assert fix_hbars._plain_silence_after(1, {1: 5}, [True, False, False, False, True]) == 2


# --------------------------------------------------------------- page text

def test_bracketed_alterations_are_parsed():
    from app.chord_names import parse_chord
    flat13 = parse_chord("D7(b13)")
    assert flat13["kind"] == "dominant" and flat13["degrees"] == [(13, -1, "add")]
    assert parse_chord("C7(#11)")["degrees"] == [(11, 1, "add")]
    assert parse_chord("F7(b9)")["degrees"] == [(9, -1, "add")]
    sus = parse_chord("G7(sus4)")
    assert (sus["kind"], sus["kind_text"]) == ("suspended-fourth", "7sus4"), sus
    assert parse_chord("C(sus4)")["kind"] == "suspended-fourth"
    assert parse_chord("Csus4(sus4)") is None, "one suspension, not two"


def test_chord_name_with_no_note_under_it_goes_on_its_beat():
    """A name printed over a beat where the written rhythm has a rest or
    a held note stands on that beat, by its place along the bar."""
    from fractions import Fraction

    from app import lead_chords
    beat, length = Fraction(4), Fraction(16)          # 4/4, divisions 4
    assert lead_chords._beat_by_place(0.66, length, beat, Fraction(-1)) == 12
    assert lead_chords._beat_by_place(0.0, length, beat, Fraction(-1)) == 0
    # later than the name before it, and never past the bar's end
    assert lead_chords._beat_by_place(0.0, length, beat, Fraction(2)) == 4
    assert lead_chords._beat_by_place(0.9, length, beat, Fraction(12)) is None
    measure = ET.fromstring(
        "<measure><attributes><divisions>4</divisions></attributes>"
        + note(2) + "<note><rest/><duration>14</duration><voice>1</voice></note></measure>")
    moments = lead_chords._score_onsets(measure)
    pos, offset = lead_chords._position(measure, moments, Fraction(12))
    assert measure[pos] is moments[1][1] and offset == 10


def test_metronome_note_glyph_is_told_from_letters():
    import cv2
    import numpy as np

    from app import page_words
    il = 18
    quarter = np.zeros((54, 20), np.uint8)
    cv2.ellipse(quarter, (9, 45), (9, 6), -20, 0, 360, 1, -1)
    quarter[0:45, 16:19] = 1
    assert page_words._note_glyph(quarter.astype(bool), il) == "quarter"
    half = np.zeros((54, 20), np.uint8)
    cv2.ellipse(half, (9, 45), (9, 6), -20, 0, 360, 1, 2)
    half[0:45, 16:19] = 1
    assert page_words._note_glyph(half.astype(bool), il) == "half"
    letter = np.zeros((54, 20), np.uint8)          # an "L": no head
    letter[:, 0:3] = 1
    letter[50:, :] = 1
    assert page_words._note_glyph(letter.astype(bool), il) is None


def test_digit_loops_decide_six_eight_nine():
    import cv2
    import numpy as np

    from app import page_words
    eight = np.zeros((34, 18), np.uint8)
    cv2.circle(eight, (9, 8), 6, 1, 3)
    cv2.circle(eight, (9, 24), 7, 1, 3)
    assert page_words._digit_text(eight.astype(bool)) == "8"
    six = np.zeros((34, 18), np.uint8)
    cv2.circle(six, (9, 24), 7, 1, 3)
    six[2:22, 2:5] = 1
    assert page_words._digit_text(six.astype(bool)) == "6"
    nine = six[::-1].copy()
    assert page_words._digit_text(nine.astype(bool)) == "9"


def test_pedal_line_is_found_and_a_tie_is_not():
    import numpy as np

    from app import page_ink
    il = 18
    ink = np.zeros((200, 600), bool)
    ink[100:137, 20:76] = True                      # "Ped." letters
    ink[134:137, 80:400] = True                     # its line, at the foot
    ink[115:137, 398:401] = True                    # the release tick up
    assert page_ink.pedal_line_end(ink, (20, 100, 56, 37), il) == 400
    ink[115:137, 398:401] = False                   # no tick: a tie or slur
    assert page_ink.pedal_line_end(ink, (20, 100, 56, 37), il) is None


def test_header_lines_agree_only_when_read_alike():
    from app import fix_titles
    assert fix_titles._agree("Wilhelm Miiller", "Wilhelm Mi\u2018lller", fix_titles.CREDIT_AGREEMENT)
    assert not fix_titles._agree("559. 2018", "Sep. 2013", fix_titles.CREDIT_AGREEMENT)
    assert not fix_titles._agree("Aw. - 2m IleAuz", "Age. - R4F Kravz", fix_titles.CREDIT_AGREEMENT)
    assert fix_titles._agree("ELECTRIC 0", "Electric Piano", fix_titles.PART_NAME_LIKE)


def _line_image(glyphs: list[tuple[int, int, bool]], base: int = 80, gap: int = 6,
                word_gap: int = 30):
    """A white strip with one printed line drawn as solid blocks: each
    glyph (height, holes, starts a new word) sits on `base`. A glyph with
    a hole has a white square punched in it."""
    import numpy as np
    from PIL import Image

    img = np.full((120, 40 + 40 * len(glyphs) + word_gap * len(glyphs)), 255, np.uint8)
    x = 20
    for height, holes, new_word in glyphs:
        if new_word and x > 20:
            x += word_gap
        img[base - height:base, x:x + 22] = 0
        for i in range(holes):
            top = base - height + 4 + i * (height // 2)
            img[top:top + max(3, height // 2 - 8), x + 7:x + 15] = 255
        x += 22 + gap
    return Image.fromarray(img), (10, 10, x + 10, base + 4)


def test_small_caps_are_told_from_capitals_and_lower_case_by_their_ink():
    from app import fix_titles
    # "A TRIBUTE": capitals 40 px, the rest small capitals 33 px
    page, box = _line_image([(40, 1, True), (40, 0, True)] + [(33, 0, False)] * 6)
    glyphs = fix_titles._glyphs(page, box)
    assert [g["kind"] for g in glyphs] == ["cap", "cap"] + ["small"] * 6
    assert fix_titles._small_caps_ink(glyphs)
    assert fix_titles._small_caps_case("A TRIBUTE", glyphs) == "A Tribute"
    # "ABBA GOLD": every letter full height - capitals, not small caps
    page, box = _line_image([(40, 1, True)] + [(40, 2, False)] * 3
                            + [(40, 0, True)] + [(40, 1, False)] * 3)
    assert not fix_titles._small_caps_ink(fix_titles._glyphs(page, box))
    # lower case: x-height letters far shorter than the capitals
    page, box = _line_image([(40, 0, True)] + [(26, 0, False)] * 5)
    assert not fix_titles._small_caps_ink(fix_titles._glyphs(page, box))


def test_small_caps_case_follows_the_ink_through_hyphens_and_lone_dashes():
    from app import fix_titles
    # "ARR. - SHEM-TOV": A small small . | - | S small small small - T small small
    glyphs = [{"x": i * 30, "w": 22, "h": h, "kind": k, "cap": 40, "base": 80}
              for i, (h, k) in enumerate([(40, "cap"), (33, "small"), (33, "small"),
                                          (4, "mark")])]
    glyphs.append({"x": 200, "w": 10, "h": 4, "kind": "mark", "cap": 40, "base": 80})
    word = [(40, "cap"), (33, "small"), (33, "small"), (33, "small"), (4, "mark"),
            (40, "cap"), (33, "small"), (33, "small")]
    glyphs += [{"x": 300 + i * 30, "w": 22, "h": h, "kind": k, "cap": 40, "base": 80}
               for i, (h, k) in enumerate(word)]
    assert fix_titles._small_caps_case("ARR. - SHEM-TOV", glyphs) == "Arr. - Shem-Tov"
    # a reading with another word count is not forced onto the ink
    assert fix_titles._small_caps_case("ARR. SHEM TOV", glyphs) is None


def test_a_read_the_ink_contradicts_gets_no_vote():
    from app import fix_titles
    # "8" printed: a glyph with two holes. "2013" read off "2018" must go.
    page, box = _line_image([(40, 0, True), (40, 1, False), (40, 0, False), (40, 2, False)])
    glyphs = fix_titles._glyphs(page, box)
    assert [g["holes"] for g in glyphs] == [0, 1, 0, 2]
    assert fix_titles._holes_agree(["2018"], glyphs)
    assert not fix_titles._holes_agree(["2013"], glyphs)
    # "RAFI": the R has a hole and sits on the baseline, so "E" and "Q" are out
    page, box = _line_image([(40, 1, True), (40, 1, False), (40, 0, False), (40, 0, False)])
    glyphs = fix_titles._glyphs(page, box)
    assert fix_titles._holes_agree(["RAFI"], glyphs)
    assert not fix_titles._holes_agree(["EAFI"], glyphs)
    assert not fix_titles._holes_agree(["QAFI"], glyphs)


def test_a_credit_line_needs_one_reading_well_ahead_of_any_other():
    from app import fix_titles
    sure = [["Sep.", "2018"]] * 6 + [["SEP", "2018"]] * 2 + [["Sep.", "2013"]] * 2
    assert fix_titles._whole_line_vote(sure) == "Sep. 2018"
    split = [["Sep.", "2018"]] * 4 + [["Sep.", "2013"]] * 3 + [["5609"]] * 3
    assert fix_titles._whole_line_vote(split) is None
    # the winning form keeps the punctuation tesseract tends to drop
    colon = [["עיבוד", "יצחק"]] * 4 + [["עיבוד:", "יצחק"]] * 4
    assert fix_titles._whole_line_vote(colon) == "עיבוד: יצחק"


def test_header_lines_are_classified_by_their_words_and_place():
    from app import fix_titles
    c = fix_titles._classify
    assert c("Arr. - Rafi Krauz", "right", []) == "arranger"
    assert c("arr. Ron Sebregts", "right", []) == "arranger"
    assert c("Transcribed by", "right", []) == "arranger"
    assert c("Arranged by PAUL YODER", "right", []) == "arranger"
    assert c("עיבוד: נחמן יריב", "right", []) == "arranger"
    assert c("By PAUL DESMOND", "right", []) == "composer"
    assert c("לחן: מתי כספי", "right", []) == "composer"
    assert c("מילים: נתן זך", "right", []) == "lyricist"
    assert c("Sep. 2018", "right", []) == "date"
    assert c("נובמבר2025", "right", []) == "date"
    assert c("All Rights Reserved", "right", []) == "rights"
    assert c("© Copyright 1998 by Peer", "center", []) == "rights"
    assert c("“ Dancing Queen”", "left", []) == "subtitle"
    assert c("Electric Piano", "left", ["Electric Piano"]) == "part name"
    assert c("Percussion 3", "left", []) == "part name"
    assert c("Basses", "center", []) == "part name"     # a short centred label
    assert c("W.W./Glockenspiel", "right", []) is None  # a cue over the staff
    assert c("Arranged for Band by W.J. DUTHOIT", "left", []) == "arranger"
    # what a header also prints and is no credit
    assert c("Allegro moderato", "left", []) is None
    assert c("Moderately Fast", "left", []) is None
    assert c("Full recording on / Volledige opname op", "right", []) is None
    assert c("De Haske Publications BV, P.O. Box 744", "left", []) is None
    assert c("Arranged for", "left", []) == "arranger"    # no name: _name_creators drops it
    # a misread of capitals flips case inside a word; a printed word does not
    assert fix_titles._case_flips("cAAlcAro") and not fix_titles._case_flips("McCARTNEY Shem-Tov")


def _header_score(tmp: Path) -> Path:
    path = tmp / "score.musicxml"
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<score-partwise version="4.0">'
        "<work><work-title>Shem Tov Levi</work-title></work>"
        "<movement-title>Brown</movement-title>"
        "<identification><creator type=\"composer\">W.W./Glockenspiel</creator>"
        "<encoding><software>x</software></encoding></identification>"
        "<defaults><scaling><millimeters>7</millimeters><tenths>40</tenths></scaling>"
        "<page-layout><page-height>1700</page-height><page-width>1200</page-width>"
        "</page-layout></defaults>"
        '<credit page="1"><credit-type>composer</credit-type>'
        '<credit-words default-x="1000" default-y="1500">Aw. - 2m IleAuz</credit-words></credit>'
        '<credit page="1"><credit-type>composer</credit-type>'
        '<credit-words default-x="1000" default-y="1450">W.W./Glockenspiel</credit-words></credit>'
        '<part-list><score-part id="P1"><part-name>Electric Piano</part-name></score-part>'
        '</part-list><part id="P1"><measure number="1"/></part></score-partwise>',
        encoding="utf-8")
    return path


def test_page_numbers_the_engine_filed_as_rights_are_dropped():
    """Danzon: the engine wrote "- 5 -", "~ 6" and the publisher's town as
    `rights`. Only a copyright notice is one, and the page's own reading
    of it replaces the engine's."""
    from app import fix_titles
    from app.fix_titles import PageLine

    def rights_after(lines, name):
        path = _header_score(scratch(name))
        text = path.read_text(encoding="utf-8").replace(
            "<encoding>", "<rights>Eindhoven, The Netheziands</rights><rights>- 5 -</rights>"
            "<rights>(c) 1998 Peer</rights><encoding>")
        path.write_text(text, encoding="utf-8")
        fix_titles.apply_page_text(path, lines, (2480, 3509))
        ident = ET.parse(path).getroot().find("identification")
        return [r.text for r in ident.findall("rights")]

    title = PageLine("Danzon no. 2", (1012, 135, 1538, 199), "title", "center")
    # nothing read from the page: the engine's notice stays, the rest goes
    assert rights_after([title], "rights-engine") == ["(c) 1998 Peer"]
    # the page's notice was read: it is the only one
    read = PageLine("© Copyright 1998, 2009 by Peer", (1455, 3357, 2308, 3395), "rights", "right")
    assert rights_after([title, read], "rights-page") == ["© Copyright 1998, 2009 by Peer"]


def test_page_text_goes_to_the_fields_notation_programs_read():
    from app import fix_titles
    from app.fix_titles import PageLine
    path = _header_score(scratch("header-fields"))
    lines = [PageLine("A Tribute to Shem-Tov Levy", (455, 63, 2017, 191), "title", "center"),
             PageLine("Electric Piano", (176, 189, 420, 228), "part name", "left"),
             PageLine("Arr. - Rafi Krauz", (2057, 279, 2301, 310), "arranger", "right",
                      name="Rafi Krauz"),
             PageLine("Sep. 2018", (2164, 329, 2301, 361), "date", "right"),
             PageLine("© Rafi Krauz 2018", (867, 3299, 1790, 3334), "rights", "center")]
    # the engine's misread of the arranger line overlaps ours and goes;
    # its staff label typed "composer" keeps its text but not the type
    fix_titles.settle_engine_credits(path, lines, {"Aw. - 2m IleAuz": (2050, 275, 2300, 312)})
    assert fix_titles.apply_page_text(path, lines, (2480, 3509)) == 5
    root = ET.parse(path).getroot()
    assert root.findtext("work/work-title") == "A Tribute to Shem-Tov Levy"
    assert root.find("movement-title") is None       # OSMD would draw a second title
    ident = root.find("identification")
    # the engine's creator that only repeated its mistyped label is gone
    assert [(c.get("type"), c.text) for c in ident.findall("creator")] == \
        [("arranger", "Rafi Krauz")]
    assert [r.text for r in ident.findall("rights")] == ["© Rafi Krauz 2018"]
    assert [c.tag for c in ident] == ["creator", "rights", "encoding"]
    credits = {c.findtext("credit-words"): c for c in root.findall("credit")}
    assert "Aw. - 2m IleAuz" not in credits
    assert credits["W.W./Glockenspiel"].find("credit-type") is None
    arr = credits["Arr. - Rafi Krauz"]
    assert arr.findtext("credit-type") == "arranger"
    words = arr.find("credit-words")
    assert words.get("justify") == "right" and float(words.get("default-x")) > 1100
    assert credits["Electric Piano"].find("credit-words").get("justify") == "left"
    # the date is printed under the arranger on the same side: one credit
    # holds both lines, each with its type, so a renderer stacks them
    assert [t.text for t in arr.findall("credit-type")] == ["arranger", "date"]
    assert [w.text for w in arr.findall("credit-words")] == ["Arr. - Rafi Krauz", "\nSep. 2018"]
    # tidying keeps every typed line of ours, the part label included
    tree = ET.parse(path)
    postprocess.tidy_credits(tree)
    kept = [t.text for c in tree.getroot().findall("credit") for t in c.findall("credit-type")]
    assert {"title", "part name", "arranger", "date", "rights"} <= set(kept)
    assert [c.text for c in tree.getroot().iter("creator")] == ["Rafi Krauz"]


def test_title_takes_the_accents_the_file_name_kept():
    from app import fix_titles
    assert fix_titles._accents_from("Danzon no. 2", "Danzón Nº 2") == "Danzón no. 2"
    assert fix_titles._accents_from("ABBA GOLD", "Abba Gold") == "ABBA GOLD"
    assert fix_titles._accents_from("EL GATO MONTES", "El Gato Montés") == "EL GATO MONTÉS"


def test_text_score_counts_what_the_page_prints():
    sys.path.insert(0, str(REPO / "local_bench"))
    import text_score
    path = _header_score(scratch("text-score"))
    ref = {"title": "A Tribute to Shem-Tov Levy", "subtitle": None, "composer": None,
           "arranger": "Rafi Krauz", "date": "Sep. 2018", "rights": None,
           "part_name": ["Electric Piano"], "dynamics": 0}
    pct, rows = text_score.score(path, ref)
    # title, arranger, date miss; the engine's staff label typed composer
    # is invented text; part name and dynamics hit
    assert round(pct) == round(100 * 2 / 6), rows
    from app import fix_titles
    from app.fix_titles import PageLine
    lines = [PageLine("A Tribute to Shem-Tov Levy", (455, 63, 2017, 191), "title", "center"),
             PageLine("Arr. - Rafi Krauz", (2057, 279, 2301, 310), "arranger", "right",
                      name="Rafi Krauz"),
             PageLine("Sep. 2018", (2164, 329, 2301, 361), "date", "right")]
    fix_titles.settle_engine_credits(path, lines, {})
    fix_titles.apply_page_text(path, lines, (2480, 3509))
    pct, rows = text_score.score(path, ref)
    assert pct == 100.0, rows
    # capitals are not the small-caps title the page prints
    assert not text_score.matches("A Tribute to Shem-Tov Levy", "A TRIBUTE TO SHEM-TOV LEVY")
    assert text_score.matches("Danzón no. 2", "Danzon no. 2")


def test_export_measures_take_the_number_of_their_stack():
    """Audiveris writes a multirest stack as one measure with
    <multiple-rest> and a bare rest measure for each further bar, and
    leaves a CAUTIONARY stack out. Numbering the export by stack ordinal
    put every mark after the first multirest bars too late (Bacchanale's
    letter 76 went to bar 123). Each measure must take its own bar."""
    from app import fix_hbars

    def system(stacks):
        return ('<system><part><staff><lines>' + '<line/>' * 5
                + '</lines></staff></part>' + "".join(
                    f'<stack left="{i}" right="{i + 1}"'
                    + (f' special="{sp}"' if sp else '') + '/>'
                    for i, sp in enumerate(stacks)) + '</system>')

    omr = scratch("omr") / "export-numbers.omr"
    with zipfile.ZipFile(omr, "w") as z:
        # system 1: a bar, a 3-bar multirest, a bar, a courtesy signature;
        # system 2: a 2-bar multirest, a bar.
        z.writestr("sheet#1/sheet#1.xml", "<sheet><page>"
                   + system([None, "MULTI_REST", None, "CAUTIONARY"])
                   + system(["MULTI_REST", None]) + "</page></sheet>")
    numbers = [1, 2, 5, 6, 6, 8]      # stack_numbers: one per stack

    def bar(rest=None, new_system=False):
        return ('<measure>' + ('<print new-system="yes"/>' if new_system else '')
                + (f'<attributes><measure-style><multiple-rest>{rest}'
                   '</multiple-rest></measure-style></attributes>' if rest else '')
                + '<note><rest/><duration>4</duration></note></measure>')

    export = scratch("omr") / "export-numbers.musicxml"
    export.write_text("<score-partwise><part id='P1'>"
                      + bar() + bar(3) + bar() + bar() + bar()
                      + bar(2, new_system=True) + bar() + bar()
                      + "</part></score-partwise>")
    assert fix_hbars.export_bar_numbers(omr, export, numbers) == [
        1, 2, 3, 4, 5, 6, 7, 8]
    # an export bar no stack accounts for is left unnumbered
    export.write_text("<score-partwise><part id='P1'>"
                      + bar() + bar(3) + bar() + bar() + bar() + bar()
                      + bar(2, new_system=True) + bar() + bar()
                      + "</part></score-partwise>")
    assert fix_hbars.export_bar_numbers(omr, export, numbers) == [
        1, 2, 3, 4, 5, None, 6, 7, 8]


def test_marks_are_not_placed_by_number_when_the_export_outruns_the_page():
    """The page numbering has one entry per bar on the page. An export with
    more bars than that used to stop the step with an IndexError."""
    def score(bars):
        return ("<score-partwise><part id='P1'>" + "".join(
            f"<measure number='{i + 1}'>{body}<note><pitch><step>C</step>"
            "<octave>4</octave></pitch><duration>4</duration></note></measure>"
            for i, body in enumerate(bars)) + "</part></score-partwise>")

    letter = ("<direction><direction-type><rehearsal>A</rehearsal>"
              "</direction-type></direction>")
    folder = _SCRATCH / "export-outruns-page"
    folder.mkdir()
    base, export = folder / "base.musicxml", folder / "export.musicxml"
    base.write_text(score(["", "", ""]))
    export.write_text(score(["", "", letter]))
    assert postprocess.graft_numbered(base, export, [1, 2]) == 0
    assert postprocess.graft_numbered(base, export, [1, 2, 3]) == 1
    assert ET.parse(base).getroot().findall("part/measure")[2].find(
        ".//rehearsal").text == "A"


def _partitura():
    sys.path.insert(0, str(REPO / "local_bench"))
    import partitura

    return partitura


def _five_lines(top: float, left: float = 100, right: float = 1900, il: float = 20):
    """A partitura Staff of five flat lines from `top`."""
    p = _partitura()
    lines = []
    for k in range(5):
        y = top + k * il
        line = ET.Element("line")
        for x in (left, right):
            ET.SubElement(line, "point", x=str(x), y=str(y))
        lines.append(line)
    return p.Staff(5, left, right, lines=lines, il=il)


def test_text_score_ends_page_one_for_every_part_at_the_first_parts_break():
    """A score writes <print new-page> in its first part only: page 1 of
    every other part ends there too (it counted all 172 bars of Abba's
    drum part as page 1, 26 dynamics where the page prints 3)."""
    sys.path.insert(0, str(REPO / "local_bench"))
    import text_score

    def part(pid, n, breaks):
        out = f'<part id="{pid}">'
        for i in range(n):
            out += f'<measure number="{i + 1}">'
            if i in breaks:
                out += '<print new-page="yes"/>'
            out += '<direction><direction-type><dynamics><f/></dynamics></direction-type></direction>'
            out += "</measure>"
        return out + "</part>"

    root = ET.fromstring(f'<score-partwise>{part("P1", 6, {2})}{part("P2", 6, set())}</score-partwise>')
    assert len(list(text_score._page1_measures(root))) == 4
    assert sum(len(list(m.iter("dynamics"))) for m in text_score._page1_measures(root)) == 4


def test_a_neighbour_lines_descenders_are_not_read_into_a_copyright_line():
    """Copyright lines stand a few pixels apart: the crop of one takes in
    the descenders of the line above and the capitals of the one below.
    Ink less than half inside the line's own rows is whited out."""
    import numpy as np
    from PIL import Image

    from app import fix_titles

    img = np.full((60, 200), 255, np.uint8)
    img[0:14, 20:26] = 0     # a descender of the line above, mostly above the line
    img[20:40, 40:52] = 0    # a letter of this line
    img[22:38, 60:70] = 0    # another
    img[36:60, 90:96] = 0    # a capital of the line below, mostly below
    out = np.asarray(fix_titles._own_ink(Image.fromarray(img), 20, 20))
    assert (out[0:14, 20:26] == 255).all()
    assert (out[36:60, 90:96] == 255).all()
    assert (out[20:40, 40:52] == 0).all() and (out[22:38, 60:70] == 0).all()


def test_read_words_are_held_against_the_glyphs_in_their_own_box():
    """With each word's box, a word lines up with the glyphs inside it,
    and a lower-case letter must stand as tall as its kind: "Stockhoim"
    (an "i" read off an "l") meets a full-height glyph and is refuted;
    "Stockholm" is not."""
    from app import fix_titles

    def g(x, kind, holes=0):
        return {"x": x, "w": 10, "kind": kind, "holes": holes, "drop": 0}

    # S t o c k h o l m: capital, then t/k/h/l rise to the capitals
    kinds = ["cap", "cap", "small", "small", "cap", "cap", "small", "cap", "small"]
    holes = [0, 0, 1, 0, 0, 0, 1, 0, 0]
    glyphs = [g(10 + 12 * i, k, h) for i, (k, h) in enumerate(zip(kinds, holes))]
    box = [(0, 10 + 12 * 9)]
    assert fix_titles._holes_agree(["Stockholm"], glyphs, box)
    assert not fix_titles._holes_agree(["Stockhoim"], glyphs, box)
    # an x-height letter read on a full-height glyph elsewhere: "Swedcn" is fine
    # by holes but "o" on the "l" fails the same way
    assert not fix_titles._holes_agree(["Stockhoom"], glyphs, box)


def test_dynamics_found_in_the_ink_are_the_books_own_glyphs():
    """Each dynamic Audiveris read well is searched for over every sheet:
    the copies it missed are found, a lone misread of the same kind is
    not kept when the ink does not confirm it, the f inside an mf is not
    a second dynamic, and a letter in the left margin is not one."""
    import numpy as np

    p = _partitura()
    ink = np.zeros((800, 2000), bool)
    f_glyph = np.zeros((30, 20), bool)
    f_glyph[2:28, 9:12] = True
    f_glyph[2:5, 9:18] = True
    f_glyph[12:15, 5:15] = True
    m_glyph = np.zeros((20, 26), bool)
    m_glyph[4:20, 2:5] = m_glyph[4:20, 11:14] = m_glyph[4:20, 20:23] = True
    m_glyph[4:7, 2:23] = True

    def put(glyph, x, y):
        ink[y:y + glyph.shape[0], x:x + glyph.shape[1]] = glyph

    for x, y in ((300, 150), (700, 400), (1200, 150)):   # three f
        put(f_glyph, x, y)
    put(m_glyph, 900, 410)                                  # an mf
    put(f_glyph, 928, 400)
    put(f_glyph, 40, 400)                                   # in the margin

    def dyn(shape, x, y, w, h, grade="0.79"):
        el = ET.Element("dynamics", shape=shape, grade=grade)
        ET.SubElement(el, "bounds", x=str(x), y=str(y), w=str(w), h=str(h))
        return el

    root = ET.Element("sheet")
    for el in (dyn("DYNAMICS_F", 300, 150, 20, 30), dyn("DYNAMICS_F", 700, 400, 20, 30),
               dyn("DYNAMICS_MF", 900, 400, 48, 30)):
        root.append(el)
    staves = [_five_lines(100), _five_lines(300), _five_lines(500)]
    system = p.System(0, "sheet#3", 0, staves, ET.Element("system"), il=20.0)
    found, kinds = p.ink_dynamics([system], {"sheet#3": (ink, root)})
    got = sorted((k, x // 100) for _s, x, _y, k in found)
    assert got == [("f", 3), ("f", 7), ("f", 12), ("mf", 9)], got
    assert {"f", "mf"} <= kinds
    # an engine "p" the ink was not searched for stays; one it was is dropped
    engine = [(2, 500, 500, "p"), (2, 1500, 500, "f")]
    merged = p.merge_dynamics(engine, found, kinds | {"p"}, 20.0)
    assert (2, 500, 500, "p") not in merged and (2, 1500, 500, "f") not in merged
    merged = p.merge_dynamics(engine, found, kinds, 20.0)
    assert (2, 500, 500, "p") in merged


def test_one_dynamic_per_part_in_a_column_goes_to_each_part():
    """Abba bar 1 prints f under the band's treble staff, between the
    band's bass staff and the drums, and between the drums and the shaker
    line: one f per part, each to the next part down, not two under the
    bass staff and drums."""
    p = _partitura()
    staves = [_five_lines(100), _five_lines(300), _five_lines(500), _five_lines(700)]
    system = p.System(0, "sheet#3", 0, staves, ET.Element("system"), il=20.0)
    locator = p.Locator([system])
    part_of = {id(staves[0]): 0, id(staves[1]): 0, id(staves[2]): 1, id(staves[3]): 2}
    marks = [(2, 300, 200, "f"), (2, 302, 420, "f"), (2, 301, 630, "f")]
    got = p.attach_dynamics(marks, locator, lambda st: part_of[id(st)])
    assert sorted((m[2], staves.index(m[4])) for m in got) == [(200, 0), (420, 2), (630, 3)]
    # a lone dynamic hangs under its staff
    got = p.attach_dynamics([(2, 900, 420, "p")], locator, lambda st: part_of[id(st)])
    assert staves.index(got[0][4]) == 1


def test_a_cue_names_the_staff_it_stands_over_within_a_part():
    """A cue between two staves of one part names the lower ("Hrns/Bar./
    Trb." under the band's treble staff is the bass staff's); between two
    parts, the nearer ("Drumset" just over the drums)."""
    p = _partitura()
    staves = [_five_lines(100), _five_lines(300), _five_lines(500)]
    system = p.System(0, "sheet#3", 0, staves, ET.Element("system"), il=20.0)
    part_of = {id(staves[0]): 0, id(staves[1]): 0, id(staves[2]): 1}
    pick = lambda y: staves.index(p.label_staff(system, y, lambda st: part_of[id(st)]))  # noqa: E731
    assert pick(60) == 0
    assert pick(230) == 1
    assert pick(480) == 2
    assert pick(400) == 1


def test_song_name_in_a_medley_is_read_and_goes_to_the_system_below():
    """Abba Gold conductor: “Mamma Mia” and its tempo are printed in the
    gap over the last system of the page, nearer the drum staff of the
    system above. They were given to that system (bar 52 for 55) and to
    the horn staff; the tempo, read as the two words "=" and "136", was
    not written at all. A line in quotes is a song's name; it and the
    tempo belong to the first system below them."""
    p = _partitura()
    assert p.song_name("“Mamma Mia”") == "“Mamma Mia”"
    assert p.song_name("\"Fernando\"") == "“Fernando”"
    assert p.song_name("“The winner takes it all”") == "“The winner takes it all”"
    assert p.song_name("W.W./Flug./Xylo.") is None
    assert p.song_name("“") is None
    assert p.song_name("“ = 136”") is None

    def system(top, words=()):
        el = ET.Element("system")
        inters = ET.SubElement(ET.SubElement(el, "sig"), "inters")
        for value, x, y, w in words:
            word = ET.SubElement(inters, "word", value=value)
            ET.SubElement(word, "bounds", x=str(x), y=str(y), w=str(w), h="30")
        return p.System(0, "sheet#7", 0, [_five_lines(top)], el, il=20.0)

    upper = system(1900)
    lower = system(2740, [("=", 378, 2692, 25), ("136", 418, 2677, 69)])
    assert p.system_under([upper, lower], 6, 2628) is lower
    assert p.system_under([upper, lower], 6, 3000) is None
    marks = p.read_tempos(Path("no-such-file.omr"), [upper, lower])
    assert [(m[0], m[3]) for m in marks] == [(6, 136)], marks


def test_cue_text_keeps_cues_and_drops_what_is_not_one():
    p = _partitura()
    assert p._label_text("W.W./Crn./Trp. \u2014") == "W.W./Crn./Trp."
    assert p._label_text("Hms/Bar./Trb.") == "Hrns/Bar./Trb."
    assert p._label_text("Cm./Trp.") == "Crn./Trp."
    assert p._label_text("Hrns/Alto Sax./Ten. Sax,") == "Hrns/Alto Sax./Ten. Sax"
    assert p._label_text("ad lib.)") is None          # half a line
    assert p._label_text("“Dancing Queen”") is None   # a song name
    assert p._label_text("= 100") is None
    assert p._label_text("/Glockenspiel") is None
    assert p._label_text("WINDLHINES:") is None            # no cue word: a misread
    assert p._label_text("Arranged by LES TAYL") is None   # the header's credit
    assert p._label_text("Crn./Trp. (muted)") == "Crn./Trp. (muted)"
    assert p._cue_words("Hrns/Trb./Bar./Ten. Sax.")
    assert not p._cue_words("CTen. Sax")


def test_engine_text_under_a_cue_read_here_is_not_written_twice():
    p = _partitura()
    cues = [(4, 300, 2700, "W.W./Flug./Xylo.", (526, 2672, 760, 2700))]
    engine = [(6, 238, 2694, "= 136 W.W./Flug./Xylo."), (4, 530, 2690, "W.W./Flug./Xylo"),
              (4, 310, 2628, "“Mamma Mia”")]
    assert p.engine_texts_left(engine, cues, 20.0) == [(6, 238, 2694, "= 136 W.W./Flug./Xylo."),
                                                       (4, 310, 2628, "“Mamma Mia”")]
    cues = [(6, 526, 2686, "W.W./Flug./Xylo.", (526, 2672, 760, 2700))]
    assert p.engine_texts_left(engine[:1], cues, 20.0) == []


def test_a_cue_between_systems_belongs_to_the_one_whose_ink_it_touches():
    """"W.W./Glockenspiel" two interlines under one system's last staff
    names the next system, whose notes rise to just under it."""
    import numpy as np

    p = _partitura()
    upper = p.System(0, "sheet#5", 0, [_five_lines(100)], ET.Element("system"), il=20.0)
    lower = p.System(0, "sheet#5", 1, [_five_lines(500)], ET.Element("system"), il=20.0)
    ink = np.zeros((800, 2000), bool)
    ink[430:500, 1500:1503] = True    # a stem rising from the lower system
    box = (1450, 380, 1700, 410)
    assert p.cue_system([upper, lower], ink, box) is lower
    ink[:] = False
    ink[180:300, 1500:1503] = True    # a stem hanging from the upper system
    box = (1450, 310, 1700, 340)
    assert p.cue_system([upper, lower], ink, box) is upper


def test_first_page_of_music_is_found_by_its_ink():
    """The header is read off the page image of the first sheet with a
    system, matched by ink: a cover page before it is skipped even when
    the numbers do not line up."""
    import numpy as np
    from PIL import Image

    p = _partitura()
    folder = _SCRATCH / "first-music-page"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(3)
    music = rng.random((700, 500)) < 0.15
    cover = rng.random((700, 500)) < 0.15
    Image.fromarray(np.where(cover, 0, 255).astype(np.uint8)).save(folder / "page_001.png")
    Image.fromarray(np.where(music, 0, 255).astype(np.uint8)).save(folder / "page_002.png")
    system = p.System(0, "sheet#1", 0, [_five_lines(100)], ET.Element("system"), il=20.0)
    # the sheet is #1 in the book but its page image is page_002
    assert p.first_music_page(folder, [system], {"sheet#1": (music, None)}) == folder / "page_002.png"
    assert p.first_music_page(folder, [], {}) is None


def test_score_direction_offsets_use_the_parts_own_divisions():
    """A dynamic in a percussion part must not land past its bar: the drum
    writer counts 4 to the quarter, the score path 48 (Abba bar 62)."""
    p = _partitura()
    score = ET.fromstring(
        "<score-partwise>"
        "<part id='P1'><measure number='1'><attributes><divisions>48</divisions></attributes>"
        "<direction><direction-type/><offset>144</offset></direction></measure></part>"
        "<part id='P2'><measure number='1'><attributes><divisions>4</divisions></attributes>"
        "<direction><direction-type/><offset>144</offset></direction>"
        "<direction><direction-type/><offset>5</offset></direction></measure>"
        "<measure number='2'><direction><direction-type/><offset>96</offset></direction></measure>"
        "</part></score-partwise>")
    p._offsets_in_own_divisions(score)
    offsets = [[d.findtext("offset") for d in part.iter("direction")] for part in score.findall("part")]
    assert offsets == [["144"], ["12", None, "8"]], offsets


def test_part_name_from_the_file_name_drops_the_engines_short_name():
    """"Electric Piano" on the first system, "Piano" on the rest: the
    short name is the engine's guess and goes when the name is set."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.musicxml"
        path.write_text(
            "<score-partwise><part-list><score-part id='P1'><part-name>Piano</part-name>"
            "<part-abbreviation>Piano</part-abbreviation></score-part></part-list>"
            "<part id='P1'><measure number='1'/></part></score-partwise>")
        pipeline.apply_metadata(path, "A Tribute - Electric Piano")
        part = ET.parse(path).getroot().find("part-list/score-part")
        assert part.findtext("part-name") == "Electric Piano"
        assert part.find("part-abbreviation") is None


def test_multirest_marker_survives_the_app_encoding_step():
    """The bars stay expanded and the first keeps its count, so a notation
    program draws the one long rest the page prints (Shem Tov bars 1-4)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.musicxml"
        rest = "<note><rest measure='yes'/><duration>4</duration></note>"
        path.write_text(
            "<score-partwise><part-list><score-part id='P1'><part-name>x</part-name></score-part>"
            "</part-list><part id='P1'><measure number='1'><attributes><divisions>1</divisions>"
            "<measure-style><multiple-rest>2</multiple-rest></measure-style></attributes>"
            f"{rest}</measure><measure number='2'>{rest}</measure></part></score-partwise>")
        postprocess.app_compat(path)
        root = ET.parse(path).getroot()
        assert root.findtext(".//multiple-rest") == "2"
        assert len(root.findall("part/measure")) == 2


def test_dashed_line_is_found_and_an_ottava_bracket_is_not():
    """A term's line of dashes is set wide apart; an 8va bracket's dashes
    stand close together and belong to `cross_staff.find_ottavas`."""
    import numpy as np

    from app import page_words
    il = 18
    ink = np.zeros((200, 900), bool)
    for k in range(6):                      # wide: 2.7 interlines apart
        ink[50:53, 100 + k * 57:108 + k * 57] = True
    for k in range(11):                     # close: half an interline apart
        ink[150:153, 100 + k * 18:109 + k * 18] = True
    for k in range(3):                      # too few to be a line
        ink[100:103, 600 + k * 57:608 + k * 57] = True
    runs = page_words._dash_runs(ink, il)
    assert [(a, b, int(y)) for a, b, y in runs] == [(100, 393, 51)], runs


def test_same_word_ink_matches_with_its_first_letter_hidden():
    import numpy as np

    from app import page_words
    rng = np.random.default_rng(5)
    word = rng.random((28, 40)) < 0.5
    other = rng.random((28, 40)) < 0.5
    cut = word[:, 16:].copy()
    cut[3, 5] = not cut[3, 5]
    assert page_words._same_ink(word, cut) >= page_words.SAME_WORD_INK
    assert page_words._same_ink(other, cut) < page_words.SAME_WORD_INK
def _ledger_head_ink(heads: list[tuple[int, bool]]):
    """A grand staff (tops at 50 and 250, interline 18) with half notes
    (x, flat) hanging under the third ledger line below the lower staff:
    G1 in the bass clef, the stem up, a flat drawn left of the head."""
    import cv2
    import numpy as np
    ink = np.full((420, 1000), 255, np.uint8)
    for top in (50, 250):
        for k in range(5):
            ink[top + 18 * k - 1:top + 18 * k + 1, 100:900] = 0
    for cx, flat in heads:
        for y in (340, 358, 376):
            ink[y - 1:y + 2, cx - 15:cx + 15] = 0
        cv2.ellipse(ink, (cx, 385), (11, 8), -20, 0, 360, 0, 3)
        ink[330:386, cx + 9:cx + 12] = 0
        if flat:
            sx = cx - 30
            ink[350:392, sx:sx + 3] = 0
            cv2.fillPoly(ink, [np.array([(sx, 372), (sx + 12, 376), (sx + 12, 382), (sx, 392)])], 0)
            ink[378:385, sx + 4:sx + 9] = 255
    return ink


def _ledger_head_case(name: str, heads: list[tuple[int, bool]], beats: int, lower: str = ""):
    from app import void_ledger_heads
    staves = "".join(
        f'<staff id="{sid}" left="100" right="900"><lines>'
        + "".join(f'<line><point x="100" y="{top + 18 * k}"/><point x="900" y="{top + 18 * k}"/></line>'
                  for k in range(5))
        + "</lines></staff>" for sid, top in ((1, 50), (2, 250)))
    system = ('<system id="1"><stack left="100" right="900"/><part>' + staves
              + '<measure id="1"><head-chords></head-chords></measure></part>'
              + "<sig><inters></inters><relations></relations></sig></system>")
    omr = _project(scratch("omr") / f"{name}.omr", [system], _ledger_head_ink(heads))
    head = ("<attributes><divisions>4</divisions><key><fifths>-1</fifths></key>"
            f"<time><beats>{beats}</beats><beat-type>4</beat-type></time><staves>2</staves>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
    upper = (f'<note default-x="50"><pitch><step>C</step><octave>5</octave></pitch>'
             f"<duration>{4 * beats}</duration><voice>1</voice><staff>1</staff></note>")
    path = write(f"{name}.musicxml", score([head + upper + lower]))
    return void_ledger_heads.write_ledger_heads(path, omr), path


def test_void_head_on_ledger_lines_is_read_into_an_empty_staff():
    """A half note hanging under the third ledger line below the bass staff,
    a flat before it, that Audiveris holds no head for: the empty lower
    staff of the 2/4 bar takes G-flat 1, a half note. In a 4/4 bar the one
    half note does not fill the bar and nothing is written."""
    written, path = _ledger_head_case("ledger-head", [(400, True)], beats=2)
    assert written == 1
    assert _pitches(path) == [["C5/1", "G-11/2"]]
    lower = [n for n in ET.parse(path).getroot().iter("note") if n.findtext("staff") == "2"][0]
    assert (lower.findtext("type"), lower.findtext("duration")) == ("half", "8")
    written, path = _ledger_head_case("ledger-head-short", [(400, True)], beats=4)
    assert written == 0 and _pitches(path) == [["C5/1"]]


def test_staff_read_in_part_is_completed_from_ledger_heads():
    """Two half notes under the ledger lines; the export holds the first,
    pitched and placed as printed. The second is added after it; a staff
    holding a note no head explains is left alone."""
    first = ('<backup><duration>16</duration></backup><note default-x="104"><pitch><step>G</step>'
             "<octave>1</octave></pitch><duration>8</duration><voice>5</voice><type>half</type>"
             "<staff>2</staff></note>")
    heads = [(300, False), (600, False)]
    written, path = _ledger_head_case("ledger-part", heads, beats=4, lower=first)
    assert written == 1
    assert _pitches(path) == [["C5/1", "G1/2", "G1/2"]]
    other = first.replace("<step>G</step>", "<step>A</step>")
    written, path = _ledger_head_case("ledger-part-other", heads, beats=4, lower=other)
    assert written == 0 and _pitches(path) == [["C5/1", "A1/2"]]


def _onsets(path: Path) -> list[tuple[str, int]]:
    out, now, last = [], 0, 0
    for el in ET.parse(path).getroot().find("part/measure"):
        if el.tag == "note":
            start = last if el.find("chord") is not None else now
            out.append((el.findtext("pitch/step") + el.findtext("pitch/octave"), start))
            if el.find("chord") is None:
                last, now = now, now + int(el.findtext("duration"))
        elif el.tag == "backup":
            now -= int(el.findtext("duration"))
        elif el.tag == "forward":
            now += int(el.findtext("duration"))
    return out


def test_voice_placed_against_the_print_is_moved_to_its_beat():
    """A 2/4 bar: a chord on beat 1, then a quarter printed over the first
    note of a beamed group on beat 2. The export put the quarter at the
    bar's end and the beamed group on beat 1; both move to beat 2, where
    they are printed. A bar whose times agree with the print is left
    alone."""
    from app import voice_timing
    head = one_attributes(8, 2, 4)
    pitched = lambda step, octave, d, x, voice, chord=False: (
        f'<note default-x="{x}">{"<chord/>" if chord else ""}<pitch><step>{step}</step>'
        f"<octave>{octave}</octave></pitch><duration>{d}</duration><voice>{voice}</voice></note>")
    bar = (pitched("C", 4, 8, 100, 1) + pitched("A", 4, 8, 100, 1, chord=True)
           + backup(8) + forward(16, 2) + pitched("E", 5, 8, 161, 2)
           + backup(24) + pitched("B", 4, 2, 161, 5) + pitched("C", 5, 2, 196, 5)
           + pitched("A", 4, 4, 229, 5))
    path = write("retime.musicxml", score([head + bar]))
    assert voice_timing.retime_voices(path) == 2
    assert _onsets(path) == [("C4", 0), ("A4", 0), ("E5", 8), ("B4", 8), ("C5", 10), ("A4", 12)]
    assert voice_timing.retime_voices(path) == 0
    right = (pitched("C", 4, 8, 100, 1) + pitched("E", 5, 8, 161, 1)
             + backup(16) + pitched("C", 3, 16, 100, 5))
    path = write("retime-right.musicxml", score([head + right]))
    before = path.read_text()
    assert voice_timing.retime_voices(path) == 0 and path.read_text() == before


def test_multirest_with_a_misread_head_is_not_put_in_twice():
    """Danzon page 1: a rest of 11 and then a rest of 14, and Audiveris
    read the clef change printed at the end of the 14 as a note in its
    marked bar. That note split the run of silence, the 14 found no rest
    at its number and was put in a second time: 14 bars the page does not
    print. The marked bar with the engine's own unprinted whole-bar rest
    is silence; the misread head goes. The double bar that closes the 11
    ends its last bar, and no mark or line break stays inside a rest."""
    from app import fix_hbars

    hidden = '<note print-object="no"><rest measure="yes"/><duration>16</duration></note>'
    double = '<barline location="right"><bar-style>light-light</bar-style></barline>'
    path = write("multirest_misread_head.musicxml", score([
        homr_attributes(4, 4, 4) + note(16),
        _marked(11, _rest_bar()) + double, *[_rest_bar()] * 4,
        _marked(1, _rest_bar()), '<print new-system="yes"/>' + _rest_bar(),
        *[_rest_bar()] * 4,
        _marked(14, note(8) + hidden), *[_rest_bar()] * 13, note(16)]))
    quiet(fix_hbars.reconcile, path,
          [{"stack": 1, "count": 11, "read": True}, {"stack": 2, "count": 14, "read": True}],
          [1, 2, 13, 27])
    bars = _bars(path)
    assert len(bars) == 27, len(bars)
    assert _marks(path) == [(1, 11), (12, 14)]
    assert bars[12].find("note/pitch") is None
    assert [i for i, m in enumerate(bars) if m.find("barline") is not None] == [11]
    assert [i for i, m in enumerate(bars) if m.find("print") is not None] == [12]


def test_signature_strip_inside_a_line_is_no_bar():
    """Danzon: a 6/8 bar and then 4/4, and Audiveris cut the 4/4 off as a
    narrow stack of its own, which the export wrote as a measure with
    nothing in it. The page map counts no bar there. The line also holds a
    rest of 3 the export wrote out as three measures for its one stack:
    that is the export's shape, not a line that does not fit."""
    from app import grand_staff

    strip = ("<attributes><time><beats>4</beats><beat-type>4</beat-type></time>"
             "</attributes>")
    part_xml = score([
        _grand_attributes() + _grand_bar(4), strip, _grand_bar(4),
        _marked(3, _grand_bar(4, None)), _grand_bar(4, None), _grand_bar(4, None),
        _grand_bar(4, new_system=True), _grand_bar(4)])
    systems = [
        _system([(0, 400, None), (400, 450, None), (450, 800, None),
                 (800, 1200, "MULTI_REST")]),
        _system([(0, 600, None), (600, 1200, None)]),
    ]
    printed = {0: 1, 2: 1, 3: 1, 4: 1, 5: 1}
    part = ET.fromstring(part_xml).find("part")
    assert grand_staff.fit_system_ends(part, systems, printed) == (0, 1)
    measures = part.findall("measure")
    assert len(measures) == 7
    assert all(m.find("note") is not None for m in measures)
    assert measures[1].find("attributes/time") is not None, "the 4/4 moves to its bar"


def test_time_signature_edge_in_the_header_is_no_barline():
    """Danzon bar 245: the system opens with a stacked 6 over 8 whose right
    edge is ink from the top staff line to the bottom one, standing right
    where Audiveris ends the header. It was counted as a barline and every
    number after it ran one high. The numbers at the start of every system
    must be the ones printed there."""
    from app import fix_hbars, grand_staff

    omr = next((replay.RESULTS / "convert" / "Danzón Nº 2 - Piano").glob("*.omr"))
    hbars = quiet(fix_hbars.detect_hbars, omr)
    numbers = fix_hbars.stack_numbers(omr, hbars)
    starts, ordinal = [], 0
    for system in grand_staff.page_systems(omr):
        starts.append(numbers[ordinal])
        ordinal += len(system["stacks"])
    printed = [1, 6, 11, 16, 21, 48, 52, 57, 62, 72, 78, 84, 89, 93, 98, 103, 107,
               112, 118, 126, 132, 138, 144, 149, 155, 161, 168, 173, 178, 184,
               190, 195, 201, 206, 211, 216, 221, 227, 233, 239, 245, 250, 256,
               277, 282, 288, 293, 298, 302, 308, 313, 318, 323, 328, 333, 339,
               344, 357]
    assert starts == printed, starts


def test_tempo_number_needs_the_equals_sign_beside_it():
    """tesseract lists sparse text in no reading order. The "=" of a
    metronome mark may come after its number in the list, and the "="
    before a bar number at the margin may be an accent a quarter of a
    line away (Abba Gold: "136" lost at bar 55, bar number 146 taken
    for a tempo)."""
    from app import fix_hbars
    system = ('<system>' + _staff_xml(1, 200)
              + '<stack left="100" right="900"/></system>')
    omr = _project(scratch("tempo-equals") / "p.omr", [system])
    real = fix_hbars._ocr_tsv
    try:
        # Number first, its "=" listed after it: a mark.
        fix_hbars._ocr_tsv = lambda image: [
            (560, 60, 60, 30, "136"), (520, 68, 20, 14, "=")]
        assert [m[3] for m in fix_hbars.detect_tempo_marks(omr)] == [136]
        # An "=" listed just before the number but far along the line: none.
        fix_hbars._ocr_tsv = lambda image: [
            (434, 51, 97, 29, "="), (177, 81, 54, 24, "146")]
        assert fix_hbars.detect_tempo_marks(omr) == []
    finally:
        fix_hbars._ocr_tsv = real


def test_boxed_numbers_on_a_rough_scan_and_framed_tempo_marks():
    """Abba Gold - Flugelhorn 1 prints a boxed number every five bars,
    5 to 170. Four were lost: a frame whose top side is ragged (70, 135,
    155) and a bold "8" as wide as two figures (80). Brit Olam frames a
    metronome mark, "note = 67": that is no bar number."""
    from app import page_words
    work = replay.RESULTS / "audiveris" / "work"
    omr = sorted((work / "Abba Gold - Flugelhorn 1").glob("*.omr"))[0]
    numbers = sorted(int(b[3]) for b in page_words.boxed_numbers(omr))
    assert numbers == list(range(5, 175, 5)), numbers
    omr = sorted((work / "Brit Olam - Piccolo (MS)").glob("*.omr"))[0]
    assert "67" not in [b[3] for b in page_words.boxed_numbers(omr)]


def main() -> int:
    wanted = sys.argv[1:]
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and callable(fn)
             and (not wanted or any(w in name for w in wanted))]
    import time

    failed = 0
    started = time.monotonic()
    for name, fn in tests:
        began = time.monotonic()
        try:
            note_ = fn()
            print(f"ok    {name} ({time.monotonic() - began:.1f}s)"
                  + (f"  [{note_}]" if isinstance(note_, str) else ""), flush=True)
        except Exception:
            import traceback

            failed += 1
            print(f"FAIL  {name}", flush=True)
            traceback.print_exc()
    shutil.rmtree(_SCRATCH, ignore_errors=True)
    print(f"\n{len(tests) - failed} passed, {failed} failed "
          f"in {time.monotonic() - started:.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
