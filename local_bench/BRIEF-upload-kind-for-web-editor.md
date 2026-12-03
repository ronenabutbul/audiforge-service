# Brief: ask what the piece is before upload

For the agent working on the web editor and its link to the convert server.
Written 2026-12-01.

## What to build

On the upload screen, before the file is sent, ask the user what kind of
piece it is, and send the answer to the convert server with the file. The
server uses it to choose the reader. Nothing has to change on the server.

## Why

The server guesses the kind from the page. On 2026-12-01 it took a piano
part (Shem Tov Levi - Electric Piano) for a conductor score and ran the
score reader on it. The result had the two piano staves as two separate
parts, no chord names, no title, no multi-bar rests, and 270 bars where the
page has 230. The right reader gives one part, 142 chord names and 230 bars.

The guess for piano parts is fixed on `integrate`, but a guess is still a
guess. The person uploading knows the answer.

## The server side, as it is today

`POST /upload` is multipart with two fields:

- `file`: the PDF or image (required).
- `kind`: optional. One of `drum`, `chord`, `score`, `melodic`. Leave it out,
  or send `auto`, and the server decides. Any other value is refused with
  400 and a message listing the allowed values.

A named kind overrules the detector completely. The server does not check it
against the page.

`GET /status/{job_id}` reports what was done. The fields that matter here:

- `kind`: the kind used (`drum`, `chord`, `score`, `melodic`).
- `kind_confidence`: 1.0 when the user named it.
- `kind_evidence`: `chosen at upload` when the user named it, otherwise what
  the detector measured.
- `engine`: `<kind> reader` when a reader of its own ran.
- `reader_fallback`: set when the server could not use the reader for the
  kind and took the general path instead, with the reason.

Code: `app/main.py` (`upload`, `status`, `CHOSEN_KINDS`),
`app/chart_routing.py` (`route`).

## What to ask, and what to send

Ask in musicians' words. Do not show the server's names.

| The user picks | Send `kind` |
|---|---|
| One instrument (trumpet, violin, voice, bass) | `melodic` |
| Piano or keyboard (two staves, one player) | `melodic` |
| Drums or percussion | `drum` |
| Chord chart or lead sheet with slashes | `chord` |
| Conductor score (several instruments) | `score` |
| Not sure | nothing (the server decides) |

Make "Not sure" available and safe. Do not block the upload on an answer.

## Traps

- **Piano is `melodic`, not `score`.** This is the mistake the brief exists
  to prevent. `score` means several instruments on one page. A piano part
  has two staves but one player, and the score reader splits it in two.
- **A wrong answer gives a bad result with no error.** The server trusts the
  answer. Show on the result page which reader was used (`kind` from the
  status), with a way to convert again as something else.
- **Drums with a pitched staff.** A part with drum set and timpani on two
  staves (West Side Story - Drums + Timpani) converts best as `score`
  today. Sending `drum` for it has not been tested. If a user reports a bad
  result on such a part, that is the first thing to try.
- **Wording goes in all the site's languages**, in the same change.

## How to check it

1. Upload a piano part with "Piano". Status must say `kind: melodic` and
   `kind_evidence: chosen at upload`. The result is one part with two
   staves.
2. Upload the same file with "Not sure". On a server built from `integrate`
   at or after the commit "A piano part goes to the piano pipeline" it must
   also say `kind: melodic`.
3. Upload a drum part with "Drums". Status says `kind: drum` and
   `engine: drum reader`.
4. Send `kind=piano` by hand. The server answers 400.

Test files are in `local_bench/corpus/pdf/` in the audiforge-service repo.

## Part 2: after a score converts, let the user fix a part read wrong

Added 2026-12-03. Applies only to conductor scores (`kind: score`).

The score reader decides, staff by staff, which part is the drum set. It
looks for a percussion clef in the ink, a drum word at the staff, and a
staff with no key signature or clef while the others have one. On a scan it
can still be wrong both ways: drums written as pitched notes (what happened
to Heal the World before this fix), or a pitched part read as drums.

### What the server gives you

When a score is done, `GET /status/{job_id}` has `parts`, one entry per
part, in score order:

```json
"parts": [
  {"number": 1, "name": "Part 1", "kind": "pitched", "staves": 1, "why": ""},
  {"number": 4, "name": "Drumset", "kind": "drums", "staves": 1,
   "why": "percussion clef in the ink in 16 of 16 systems; ..."}
]
```

- `kind` is `pitched` or `drums`.
- `staves` is 2 for a piano-like part. A two-staff part cannot be switched.
- `why` says what made a staff drums; `chosen at upload` when the user said so.
- `parts` is absent for anything that is not a score.

### What to send

`POST /upload` takes two more optional fields, both lists of part numbers
from the status above, comma-separated:

- `drum_parts`, for example `4` or `4,5`: these parts are drums.
- `pitched_parts`, for example `2`: these parts are not drums.

The server refuses with 400 anything that is not numbers from 1, and a
number in both fields. A number past the last part is ignored. The fields
are ignored unless the kind is `score`.

### What to build

On the result page of a score, list the parts with their names and what
each was read as ("Part 4 - Drumset: drums"). Each one-staff part gets a
switch between drums and pitched. Changing any switch offers "Convert
again", which uploads the same file with `kind=score` and the switched
parts in `drum_parts` / `pitched_parts`.

Send only the parts the user changed. A part left alone keeps whatever the
reader decides on the second run.

### Trap

The part numbers belong to one conversion of one file. Do not reuse them
for a different file, or after the user picked a different kind.

### How to check it

1. Upload `Heal the World - Conductor` as `score`. `parts` lists four, the
   fourth `Drumset`, `kind: drums`.
2. Convert again with `pitched_parts=4`. Part 4 is now `pitched`, `why` is
   empty.
3. Convert again with `drum_parts=3`. Part 3 is `drums`, `why` is
   `chosen at upload`.
4. Send `drum_parts=drums`: the server answers 400.

## Open point for Ronen

Whether the question is required or skippable. This brief assumes
skippable, with "Not sure" as the default.
