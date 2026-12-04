# Brief: bars without a box in the bar map

For the agent working on the web LiveSheet and Check mode (syncsheet-web,
branch `web-score-editor`). Written 2026-12-04. Follows
`BRIEF-bar-map-for-web-livesheet.md`, which the convert service now
implements on `integrate` (commits `7a2c489` and `2a6d851`).

## What changed

`GET /review/{job_id}` now returns a map for almost every conversion, but
on one-instrument and piano parts some bars come without a place on the
page:

```json
{"index": 116, "number": "117", "page": null, "system": null, "box": null}
```

`page`, `system` and `box` are always null together. The entry is still
there, so `bars.length` equals the measure count and `bars[i].index === i`
as before.

Your parser already accepts this (`parseReviewData` in
`lib/conversion/review-data.ts`, `barPlace` returns null). What needs
attention is what the screen does when the playing or selected bar has no
place.

## Why a bar has no box

The service boxes a bar only when it is sure which printed bar it is. A bar
gets no box when:

- the conversion added it and the page has no such bar (an empty bar put
  back in front of a multi-bar rest is the common case);
- the page has the bar but the conversion read it differently (split in
  two, read twice, or missed);
- it sits in a run of identical bars that nothing on the page tells apart.

A null box never means "the next bar's box is close enough". Do not fill
the gap from the neighbours.

## How often

Measured on 27 cached one-instrument and piano pieces:

| | |
|---|---|
| Pieces with a map | 26 of 27 |
| Bars with a box, over those 26 | 98.3% |
| Typical piece | 0 to 5 bars without a box |
| Worst pieces | Aladdin - Percussion 1: 44 of 123; Brit Olam - Piccolo: 20 of 86 |

Null bars come one at a time or in short runs; Brit Olam ends with two
whole lines of them. Conductor scores, drum parts and chord charts have a
box on every bar.

A piece with under 60% of its bars placed gets no map at all: the endpoint
answers 404, as it does for a booklet of several tunes.

## What to build

**LiveSheet (the box follows the music)**

- When the playing bar has no box, keep the box on the last bar that had
  one. Do not hide it and do not jump ahead.
- Do not turn the page for a bar without a box. Turn when the next bar
  that has a box is on another page.
- If the piece starts on bars without a box, show no box until the first
  bar that has one, with the first page open.
- A multi-bar rest of N is N entries with the same box. The box staying
  still there is correct, not a null case.

**Check mode (score bar linked to the page)**

- Selecting a score bar without a box: show the page of the nearest bar
  before it that has one, with no box drawn, and say in one short line that
  this bar could not be found on the page.
- Tapping a box on the page selects the bar that owns it. Bars without a
  box cannot be reached from the page, only from the score.
- Do not mark a bar without a box as a mistake. It often is a perfectly
  good bar. It is a fair hint for the user to look at that spot, nothing
  more.

**Both**

- Wording goes in all the site's languages, in the same change.

## Traps

- **Test `box`, not `page`.** Decide "has a place" from the box. Your
  parser already nulls the page when the box is missing; keep it that way.
- **`system` restarts nowhere.** It counts systems through the whole piece
  from 0 and skips nothing, but a bar without a box has `system: null`, so
  do not compute "same system as the previous bar" across a null.
- **The boxes are already padded.** The service adds 1.5 staff spaces above
  and below and widens for leaning barlines. Remove the padding the web
  added by hand in `measure-map.ts`, or the boxes come out too tall.
- **No map is still normal.** 404 from `/review` means "show the PDF
  unlinked", exactly as before.

## How to check it

Test files are in `local_bench/corpus/pdf/` in the audiforge-service repo.
The local convert service needs a rebuild from `integrate` first.

1. Convert `Abba Gold - Clarinet 1` as one instrument. The map has 176
   bars; these ten have no box: 51, 63, 68, 116, 117, 137, 138, 154, 155,
   156 (0-based index). Bar 118 is the second printed bar of its line.
2. Play through bar 116 to 118 in LiveSheet: the box stays on bar 115,
   then moves to 118. No flicker, no page turn.
3. In Check mode select bar 116: the page stays where bar 115 is, no box,
   the one-line note shows.
4. Convert `Adele - Trombone 1 (MS)`: 126 bars, every one with a box.
   Nothing about this piece should look different from before.
5. Convert `Charles Aznavour - Percussion 1` as one instrument (`kind=melodic`):
   `/review` answers 404 and the PDF shows unlinked.

Pictures of every page with its boxes, for 26 pieces, are in
`~/Downloads/converted/bar-map-check-melodic/` on Ronen's Mac. A bar with
no coloured box in those pictures is a null bar.

## Open point for Ronen

Whether Check mode should list the bars without a box somewhere (a short
"could not be found on the page" list), or only say so when one is
selected. This brief assumes only when selected.
