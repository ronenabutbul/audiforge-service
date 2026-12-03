# Brief: a bar map with every conversion, for the web LiveSheet and Check mode

From: the web side (syncsheet-web, branch `web-score-editor`). Date: 2026-12-03.
For: the agent that owns audiforge-service. Nothing here was edited in this repo.

## Why

The website now shows a converted piece's ORIGINAL PDF with a box on the bar
that is playing (page turns, repeats, jumps, multi-bar rests, tempo), and the
editor's Check mode links each score bar to its place on the PDF. Both read
one file per piece. It works today on real data only because a dev helper
pulled `reader/htw.measures.json` out of the container by hand. It has to come
with every conversion.

## What to serve

`GET /review/{job_id}` on the service, JSON, 200 when the job is finished,
404 when there is no map. Our server (`syncsheet-server`, uncommitted on
`release/app-store-compliance`) already calls exactly this right after
`/download/{job_id}`, keeps it beside the result, and serves it as
`GET /api/v1/review/{job_id}`. The web stores it as
`web-conversions/<pieceId>.review.json`. A 404 is fine and never fails a job.

The exact shape the web parses (`lib/conversion/review-data.ts`):

```json
{
  "schema_version": 1,
  "kind": "score",
  "engine": "score reader",
  "page_box": "rendered page, rotation applied",
  "checks": [],
  "bars": [
    { "index": 0, "number": "1", "page": 1, "system": 0,
      "box": [0.0702, 0.1162, 0.3403, 0.2323] }
  ],
  "flags": []
}
```

Rules, each one checked by the web:

1. **One entry per `<measure>` of the result you return**, in file order,
   `bars[i].index == i`, same count as every part's measures. A different
   count makes the web drop the whole map (it shows the PDF plain and says
   why) rather than light the wrong bar.
2. **`box` = `[left, top, width, height]`, each 0..1 of the PDF page as PDF.js
   shows it**: `/Rotate` applied, origin top left. Fractions of the sheet
   picture are right as long as the sheet is the whole rendered page.
   Span ALL staves of the system (a conductor score lights the whole system).
3. **`page` = 1-based page of the uploaded PDF**, not the sheet index. They
   differ as soon as a page is skipped (`audiveris_pages_skipped`, covers,
   blank pages).
4. A bar with no place on the page (an invented filler bar) gets
   `"page": null, "box": null`, never a guess.
5. **Built after the last step that can change the bar count** (or remapped by
   it), and **for every reader path**, not only the score reader.
6. **Kept beyond the job folder's life** until `/download` has been called.
   The web deletes the service job right after finishing.
7. `checks` / `flags` may stay empty for now. When you add them, name only
   checks that actually ran.

## What exists today (read from `integrate`, and from the running container)

| Reader path | Bar map? | Notes |
|---|---|---|
| Score reader (`partitura.py`, line ~3683, `measure_map`) | Yes, `reader/<title>.measures.json` | Matches the result 1:1 on both real jobs (htw 50 = 50, California Dreamin 68 = 68). |
| Drum reader (`drum_grid.py --ink`) | No | Writes `.readings.json` only. |
| Chord reader (`chord_chart.py`) | No | Nothing per bar. |
| Melodic path (homr + Audiveris, `pipeline.finish`) | No | This path also merges pages, may split or pad tunes, and fills bars, so a map must be made after `finish` or carried through it. |

What the score reader's map lacks (the web had to recover it by hand):

- **Page pixel size.** x/y are pixels of the sheet picture; its size is only
  in the `.omr` (`sheet#N/sheet#N.xml` `<picture width height>`; htw: 2480 x
  3506, PDF 841.68 x 595.2 pt with `/Rotate 270`, so 300 dpi portrait).
- **PDF page number.** Only `sheet` (0-based sheet index) and `sheet_name`;
  the page comes from `book.xml` `<sheet number><input><number>`.
- **A padded box.** `y_top`/`y_bottom` are the outer staff lines; the web
  adds 1.5 interlines above and below and widens by `lean` so stems and
  beams sit inside. Fine to keep that on the web, or do it once here.
- Steps after the map is written on this path (`structure_marks.place_on_score`,
  `page_text`) do not change the bar count; nothing in `main.py` runs after
  the reader. Keep it that way, or rebuild the map last.
- Unknown, please confirm: does a printed multi-bar rest become ONE map entry
  and one `<measure>` (with `<multiple-rest>`), or several? Either works on
  the web as long as the map and the file agree.

Job folder in the container: `/tmp/omr-jobs/<job_id>/` with `input.pdf`,
`page_NNN.png`, `audiveris-work/input.omr`, `reader/<title>.musicxml` and
`reader/<title>.measures.json`.

## Acceptance checks

1. Convert htw as `score`: `GET /review/{id}` returns 50 bars, every one with
   `page` 1..6 and a box; bar 1's box on page 1 is about
   `[0.07, 0.12, 0.34, 0.23]` (the web's dev conversion of the same job).
2. Same for a drum chart, a chord chart and a melodic part: count equals the
   result's `<measure>` count, boxes on the right page.
3. A PDF with a blank first page: bar 1 says `page: 2`.
4. A result where the pipeline adds or removes bars after reading: the map
   still matches, or the endpoint returns 404 (never a shifted map).
5. After `DELETE`/cleanup of the job, the endpoint returns 404, and before
   that it survives as long as `/download` does.

The web proof to compare against: site `http://localhost:3901/dashboard/library/pieces/fd9840e1-0b8e-42c0-8f09-461acb4a1df6?view=pdf`
(local stack), dev helper `syncsheet-web/scripts/dev-livesheet-attach.sh`,
normaliser `syncsheet-web/lib/livesheet/measure-map.ts`.
