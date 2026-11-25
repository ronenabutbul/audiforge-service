#!/usr/bin/env python
"""Score the page text of a converted MusicXML against a hand-written
reference: title, subtitle, composer, arranger, date, rights, part name,
the dynamics on page 1 and the staff/part labels on page 1.

Usage:
    .venv-homr/bin/python text_score.py <result.musicxml> <reference.json>

The reference (see text_refs/) is written from the printed page, never
from our output:

    {"piece": "...", "page": "where it was read from",
     "title": "ABBA GOLD", "subtitle": "Dancing Queen" | null,
     "composer": null, "arranger": "Ron Sebregts", "date": null,
     "rights": ["...", "..."], "part_name": ["..."],
     "dynamics": 4, "labels": ["Band", "Drumset", ...]}

A text field (or each line of a list) is a hit when the file holds a
value of that kind matching it letter for letter (case kept, accents,
spacing and punctuation aside; a ratio of CLOSE or better); a credit
with no credit-type counts for any field it matches. A field the
page does not print (null) is scored only when the file writes one - an
invented line is a miss. dynamics scores min/max of the two counts;
labels scores the share of printed labels found as text on page 1.
Prints a line per check and one percentage.
"""

from __future__ import annotations

import json
import sys
import unicodedata
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

# Two texts match at this SequenceMatcher ratio of their keys: one or two
# misread letters in a line pass, a different line does not.
CLOSE = 0.85
TEXT_FIELDS = ("title", "subtitle", "composer", "arranger", "date", "rights", "part_name")


def key(text: str) -> str:
    """Letters and digits only, accents off, case kept: "Danzón no. 2"
    and "Danzon no 2" agree, "ABBA GOLD" and "Abba Gold" do not."""
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if c.isalnum())


def matches(want: str, got: str) -> bool:
    a, b = key(want), key(got)
    if not a or not b:
        return False
    return a in b or SequenceMatcher(None, a, b).ratio() >= CLOSE


def _credits(root, kind: str) -> list[str]:
    out = []
    for c in root.findall("credit"):
        if (c.get("page") or "1") != "1":
            continue
        types = [t.text or "" for t in c.findall("credit-type")] or [""]
        words = [" ".join((w.text or "").split()) for w in c.findall("credit-words")]
        if len(types) == len(words):
            # one type per line of a stacked credit
            out += [w for t, w in zip(types, words) if t == kind]
        elif types[0] == kind:
            out.append(" ".join(words))
    return out


def _page1_measures(root):
    """Each part's measures up to the first page break. A score writes its
    `<print new-page>` in the first part only (as MusicXML asks), so the
    break found in any part ends page 1 for every part."""
    parts = root.findall("part")
    end = None
    for part in parts:
        for i, measure in enumerate(part.findall("measure")):
            pr = measure.find("print")
            if i and pr is not None and pr.get("new-page") == "yes":
                end = i if end is None else min(end, i)
                break
    for part in parts:
        yield from part.findall("measure")[:end]


def file_values(root) -> dict[str, list[str]]:
    """What the file says for each text field, from every place a
    notation program reads it."""
    ident = root.find("identification")
    creators = lambda t: [c.text or "" for c in (ident.findall(f"creator[@type='{t}']")
                                                 if ident is not None else [])]
    return {
        "title": [t for t in [root.findtext("work/work-title"),
                              root.findtext("movement-title")] if t] + _credits(root, "title"),
        "subtitle": _credits(root, "subtitle"),
        "composer": creators("composer") + _credits(root, "composer"),
        "arranger": creators("arranger") + _credits(root, "arranger"),
        "date": _credits(root, "date"),
        "rights": ([line for r in ident.findall("rights") for line in (r.text or "").split("\n")]
                   if ident is not None else [])
                  + _credits(root, "rights"),
        "part_name": [p.text or "" for p in root.iter("part-name")]
                     + [p.text or "" for p in root.iter("part-abbreviation")]
                     + _credits(root, "part name"),
    }


def score(result: Path, ref: dict) -> tuple[float, list[str]]:
    root = ET.parse(result).getroot()
    got = file_values(root)
    rows, points, total = [], 0.0, 0
    untyped = _credits(root, "")
    for field in TEXT_FIELDS:
        want = ref.get(field)
        wants = want if isinstance(want, list) else ([want] if want else [])
        have = [v for v in got[field] if key(v)]
        # an untyped credit shows on the page whatever it is: it may carry
        # a printed line, but is no claim of a kind
        shown = have + [v for v in untyped if key(v)]
        if not wants:
            if field in ref and have and field != "title":
                rows.append(f"MISS  {field:9} page prints none, file writes {have!r}")
                total += 1
            continue
        for w in wants:
            hit = any(matches(w, v) for v in shown)
            rows.append(f"{'hit ' if hit else 'MISS'}  {field:9} {w!r}"
                        + ("" if hit else f"  (file: {have!r})"))
            points += hit
            total += 1
    if "dynamics" in ref:
        n = sum(len(list(m.iter("dynamics"))) for m in _page1_measures(root))
        want = int(ref["dynamics"])
        part = 1.0 if n == want else (min(n, want) / max(n, want) if max(n, want) else 1.0)
        rows.append(f"{'hit ' if part == 1 else 'part'}  dynamics  page prints {want}, "
                    f"file has {n} on page 1 ({part:.2f})")
        points += part
        total += 1
    labels = ref.get("labels") or []
    if labels:
        texts = [w.text or "" for m in _page1_measures(root) for w in m.iter("words")]
        texts += got["part_name"]
        found = [l for l in labels if any(matches(l, t) for t in texts)]
        part = len(found) / len(labels)
        rows.append(f"{'hit ' if part == 1 else 'part'}  labels    {len(found)}/{len(labels)} "
                    f"found; missing {[l for l in labels if l not in found]!r}")
        points += part
        total += 1
    return (100.0 * points / total if total else 0.0), rows


def main() -> int:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ref = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    pct, rows = score(Path(sys.argv[1]), ref)
    print(f"# {ref.get('piece', Path(sys.argv[2]).stem)}")
    for row in rows:
        print("  " + row)
    print(f"text score: {pct:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
