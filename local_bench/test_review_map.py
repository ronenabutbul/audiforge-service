"""The melodic path's bar map (app/review_map.py `melodic`) on cached pieces.
Run: .venv-homr/bin/python test_review_map.py

No engine runs: each piece is pushed through the service's own job
(`app/main.py::_process_job`) from cached engine output by tests/replay.py,
so the map checked is the one `GET /review` would serve. A piece whose
cache is not on this machine is skipped. Each replay takes a few minutes
(the page steps call tesseract)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import replay  # noqa: E402

_SCRATCH = Path(tempfile.mkdtemp(prefix="review-map-"))
_loaded: dict = {}


def _replayed(piece: str, scratch: Path):
    """(result, status, printed bars, project) of the service job, or None
    when the piece is not cached here."""
    if piece not in replay.cached_pieces():
        print(f"SKIP {piece}")
        return None
    if "server" not in _loaded:
        _loaded["server"] = replay.load_server(REPO, _SCRATCH / "jobs")
    main = _loaded["server"]
    result, status = replay.replay_server(main, piece, scratch / "work")
    assert result is not None and status["status"] == "completed", status
    from app import fix_hbars, pipeline, structure_marks
    omr = pipeline.project_file(scratch / "work")
    printed = structure_marks.page_measure_map(omr, fix_hbars.detect_hbars(omr))
    return result, status, printed, omr


def _printed_bar(review_map, printed, omr, box) -> int:
    """Index of the printed bar whose box is `box`."""
    sheets = review_map.sheets(omr)
    found = [k for k, e in enumerate(printed)
             if review_map.box(e, sheets[e["sheet_name"]]["width"],
                               sheets[e["sheet_name"]]["height"]) == box]
    assert len(found) == 1, (box, found)
    return found[0]


def test_a_shifted_count_match_now_maps_whole() -> None:
    """Adele - Trombone 1 (MS) has as many measures as printed bars, but
    the count matched by luck (a bar put back on one side, a multirest
    read short on the other), so the old whole-piece check refused it.
    Aligned by notes, every measure has its printed bar, in order, and
    each multirest's measures share its one box."""
    from app import review_map
    with tempfile.TemporaryDirectory() as d:
        got = _replayed("Adele - Trombone 1 (MS)", Path(d))
        if got is None:
            return
        result, status, printed, omr = got
        review = status.get("review")
        assert review is not None, "no map"
        # what the job kept is what the module builds from the page
        assert review == review_map.melodic(printed, omr, result, status.get("kind"),
                                            status.get("engine"))
        bars = review["bars"]
        measures = review_map.result_measures(result)[0]
        assert len(bars) == len(measures) == 126
        assert all(b["box"] for b in bars)
        placed = [_printed_bar(review_map, printed, omr, b["box"]) for b in bars]
        assert placed == sorted(placed)
        for i, m in enumerate(measures):
            rest = m.findtext("attributes/measure-style/multiple-rest")
            if rest:
                n = int(rest)
                assert printed[placed[i]]["count"] == n, (i, n)
                assert len({placed[j] for j in range(i, i + n)}) == 1, i


def test_bars_the_page_cannot_place_are_null_and_the_rest_stay_put() -> None:
    """Abba Gold - Clarinet 1: the result has 176 measures for 174 printed
    bars. A bar put back in front of a multirest (m.51, 63, 68), the 2/4
    bar and the bar of rest after it that the printed map does not see
    (m.116-117), and bars an engine read twice near the end have no place;
    every other bar is on its own, checked against the page by eye."""
    from app import review_map
    with tempfile.TemporaryDirectory() as d:
        got = _replayed("Abba Gold - Clarinet 1", Path(d))
        if got is None:
            return
        result, status, printed, omr = got
        review = status.get("review")
        assert review is not None, "no map"
        bars = review["bars"]
        assert len(bars) == 176
        assert [b["index"] for b in bars if not b["box"]] == \
            [51, 63, 68, 116, 117, 137, 138, 154, 155, 156]
        assert all(b["page"] is None and b["system"] is None
                   for b in bars if not b["box"])
        # the two rests of 5 before the null stretch: one box each
        assert len({tuple(bars[i]["box"]) for i in range(107, 112)}) == 1
        assert len({tuple(bars[i]["box"]) for i in range(112, 116)}) == 1
        assert bars[107]["box"] != bars[112]["box"]
        # after it, m.118 is the second printed bar of the next system: the
        # first is the bar of rest (m.117) the map has no box for
        k = _printed_bar(review_map, printed, omr, bars[118]["box"])
        system = (printed[k]["sheet_name"], printed[k]["system"])
        assert (printed[k - 1]["sheet_name"], printed[k - 1]["system"]) == system
        assert (printed[k - 2]["sheet_name"], printed[k - 2]["system"]) != system
        assert bars[118]["page"] == 2
        # and its notes are the page's: a quarter rest, then six F5 eighths
        measures = review_map.result_measures(result)[0]
        notes = [(n.findtext("pitch/step") or "r") + (n.findtext("pitch/octave") or "")
                 for n in measures[118].findall("note")]
        assert notes == ["r"] + ["F5"] * 6, notes


def test_a_page_the_result_does_not_follow_is_refused() -> None:
    """Charles Aznavour - Percussion 1: a page of simile bars the engines
    read as 43 more measures than are printed. Too few measures can be
    pinned for the rest to be worth showing: no map (404)."""
    with tempfile.TemporaryDirectory() as d:
        got = _replayed("Charles Aznavour - Percussion 1", Path(d))
        if got is None:
            return
        _, status, _, _ = got
        assert status["status"] == "completed"
        assert "review" not in status or not status["review"]


if __name__ == "__main__":
    test_a_shifted_count_match_now_maps_whole()
    test_bars_the_page_cannot_place_are_null_and_the_rest_stay_put()
    test_a_page_the_result_does_not_follow_is_refused()
    print("ok")
