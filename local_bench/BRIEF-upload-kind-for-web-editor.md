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

## Open point for Ronen

Whether the question is required or skippable. This brief assumes
skippable, with "Not sure" as the default.
