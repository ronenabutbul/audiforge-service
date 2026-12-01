# Handoff: PDF to MusicXML conversion

Written 2026-11-29. This is the state of the conversion work when it moved to
one account. The chat that did the work up to here is closed; this file and
the git history replace it. Read `HANDOFF-drum-ink.md` and
`BRIEF-competitor-gaps.md` after this.

## Goal

Ronen's goal: "100% convert for all musical instruments and partitura". A PDF
becomes MusicXML with no external model, and the result is judged by a render
of it next to the original page, not by a score alone.

## Where the code is

- Repo `audiforge-service`, branch `integrate`. It is pushed to GitHub as a
  backup branch. It is 23 or more commits ahead of `main` and is NOT merged
  into `main` and NOT deployed.
- Every `wip/*` branch is merged into `integrate`. The old worktrees are gone.
- `audio_spike/` (song audio to score) is a different workstream. It is
  untracked, 8.2 GB, and exists only on this Mac. Do not `git add` it whole.
- Untracked and meant to stay until Ronen decides: `local_bench/competitor/`.

## Rules Ronen set

- Show renders, not scores. Things he must look at go in
  `~/Downloads/converted/<folder>`. Scratch under `/private/tmp` gets wiped.
- Never guess. Look at the page crop before and after a fix.
- No server deploy, no store build, no merge to `main` without his explicit
  go. One go covers only what was asked.
- Never run Audiveris and Ollama together. Check `pgrep ollama` first. When
  only post-processing changed, do not run engines at all (see below).
- Always `.venv-homr/bin/python` inside `local_bench`. Never call
  `anchor_spans`.
- Hyphens only, never em dashes, in anything written.
- Keep `~/Downloads/converted/compare-gemma-vs-gemini/` untouched.
- Each subagent gets a named model: Haiku for lookups, Sonnet for mechanical
  work, Opus for implementation, the strongest only to manage or for hard
  diagnosis.

## Commands

All from `local_bench/`.

| What | Command | Time |
|---|---|---|
| Unit tests (131 pass) | `.venv-homr/bin/python ../tests/test_pipeline.py [name filter]` | 2 min |
| Replay, server path against bench path | `.venv-homr/bin/python ../tests/replay.py --out <dir> [--pieces "<name>"]` | 25 min for 27 pieces |
| Re-finish one part from cached engine output | `.venv-homr/bin/python refinish.py "<piece>" <out dir>` | 1-4 min |
| Conductor score from cached engine output | `.venv-homr/bin/python partitura.py "results/convert/<piece>" <out.musicxml>` | 150 s for Abba |
| Side-by-side pages | `./compare_pages.sh "<original pdf>" "<result musicxml>" <out dir>` | 1 min |
| What the app's viewer draws | `./appview/appview.sh "<result musicxml>" <out dir> [first bar] [last bar]` (once: `./appview/setup.sh`) | 1 min |
| Text check, gives a percentage | `.venv-homr/bin/python text_score.py <result.musicxml> "text_refs/<piece>.json"` | instant |

`refinish.py` and `partitura.py` read `results/convert/<piece>/` and start no
engine, so they are safe while Ollama runs.

## What is done (all on `integrate`)

- Piano (Shem Tov Levi - Electric Piano): left hand on page 4 by pairing bars
  hand by hand with homr (`app/cross_staff.py::_pair_bars`), half-read staves
  replaced, low E in bar 225, repeat-bar signs in 217-224
  (`app/grand_staff.py::name_repeat_staff`).
- Header and footer text for single parts (`app/fix_titles.py`): title,
  subtitle, composer, arranger, date, rights, part name, into `work-title`,
  `creator`, `rights` and typed `<credit>`s. Lines stacked on one side go in
  ONE credit, and several copyright lines go in ONE `rights`, because
  MuseScore draws separate ones on top of each other or drops them.
- Conductor scores (`local_bench/partitura.py`): the same header reader on
  the first music page, dynamics found in the ink using the book's own glyphs
  as exemplars, in-system instrument cues, page margins taken per page.
- `graft_numbered` no longer crashes when the Audiveris export has more bars
  than the page.

Numbers:

| Piece | Text check |
|---|---|
| Shem Tov Levi - Electric Piano | 83% (was 33%) |
| Avihu Medina - Drum Set | 100% (was 67%) |
| Abba Gold - Conductor, page 1 | 98% (was 9%) |

Time per page on this Mac is about 40-55 s (Avihu 43, Shem Tov 41-43, Abba
53). Engine times in that figure come from old logs, not a fresh run. The
finishing stage is the largest share for single parts, 20-27 s per page.

Verified starting point: on 2026-11-29 the full replay ran on `integrate`
(27 pieces, 0 where the server path differs from the bench path, no step
failed) and the 101 unit tests pass.

Renders: `~/Downloads/converted/abba-conductor-text/` and
`~/Downloads/converted/shemtov-piano-compare/`.

## Open list

Updated 2026-11-29, end of the second session. Fixed that day and merged
into `integrate` (114 unit tests pass, replay 27 pieces 0 differing, 0 failed
steps): Abba page 6 line breaks (drumset direction offsets were written in
the band's divisions), Shem Tov "rit." at 226, "a tempo", the 4-bar
multirest, the part name, bars 58-59, 129-130 and 138, heads on ledger
lines, the Adele/Bacchanale bar-number mapping. Renders:
`~/Downloads/converted/abba-conductor-page6/`,
`shemtov-piano-2026-11-29/`, `danzon-piano-2026-11-29/`.

New modules: `app/rhythm_slashes.py` (stemmed slashes), `app/ledger_heads.py`
(a misplaced head moved onto its ledger line), `app/void_ledger_heads.py`
(void heads Audiveris holds no head for), `app/voice_timing.py` (a voice
block moved to its printed beat), `page_words.place_dashed_terms`.
`postprocess.app_compat` no longer strips `<multiple-rest>`: the app's
Verovio viewer reads it as a display hint. Not tested on a device.

Piano, Shem Tov:
- Bars 115-116 FIXED (fourth session): the bass clef the right hand
  takes for two bars is read by homr and missed by Audiveris;
  `cross_staff.take_clef_changes_from_homr` writes it when the notes of
  both readings stand on the same lines. Render:
  `~/Downloads/converted/shemtov-piano-clef-change/`.
- Page 4, engine misreads with no rule found yet: 110, 112, 122, 131,
  133, 134, 140, 141. Bar 143 voice order. Checked in the fourth
  session: in 110, 122, 131, 133, 134 and 140 the two engines disagree
  and neither matches the page (110 and 122 print Eb-G-Bb as one dotted
  half chord; ours has two notes or a six-note cluster, homr has the
  three pitches with mixed lengths), so there is nothing to take from
  either without guessing. 112 and 141 differ only by a dot and the
  octave order of a chord.
- Bar 93: plain and stemmed slashes mixed, left as rests.
- Repeat-bar signs in 217-224 are written out as notes (fifth session).
  Verovio, which the app's viewer uses, takes a repeat sign for the whole
  part: with the rests of the other staff it squeezed the eight bars into
  an unreadable strip. MuseScore drew the sign across the notes. Parts
  with one staff keep their signs. The "8" and "4" counts over the signs
  (bars 219, 223) go with them.
- Copyright footer not read: the hand font's R reads as "2aF1 Kkauz" and
  notes cross the line. Same on Danzon.
- Pages 1-3 and 5-7 not checked bar by bar.

Danzon:
- Extra bars FIXED (third session, 2026-11-29): 400 bars became 361 and
  all 58 systems start on their printed number. Four causes: a clef change
  read as a note inside the 14-bar rest (the rest was then put in twice),
  the missing-bar graft putting back bars taken out on purpose, 4/4 strips
  the export wrote as empty bars, and the edge of a stacked 6/8 in a
  system header counted as a barline. Render:
  `~/Downloads/converted/danzon-piano-bar-count/`.
- Time signatures FIXED (fourth session, 2026-11-29): 6/8 at 20, the
  6/8 - 4/4 pairs at 199-202, 6/8 - 7/8 - 4/4 at 233 and 245, 3/4 at 253,
  9/8 then 3/4 at 278-279. Three causes: the page-signature step was
  skipped because one multirest is written out bar by bar; staff-line
  heights were taken at the margin, wrong on a leaning scan; tesseract
  reads this font's 6 as 5 or nothing. Digits are now matched against
  three music fonts first (`grand_staff._font_digit`, shapes in
  `app/time_digit_shapes.py`, made by `make_time_digit_shapes.py`).
  Render: `~/Downloads/converted/danzon-piano-time-signatures/`.
- The doubled q=172 at 280-281 FIXED: two readers placed the same mark
  one bar apart; `page_words.place_metronomes` now removes the copy.
- The "1" over single whole-bar rests (20-22, 199-202, 281) is NOT in
  our file. MuseScore draws it on every lone bar rest as soon as a file
  holds any `<multiple-rest>` (checked with a 9-bar test file). It shows
  only in the comparison render; what the app's viewer does is unchecked.
- Ottava lines WRITTEN (fourth session): 22 "8vb" brackets under the
  bass staff and 14 "8va" over the treble staff (there was 1), notes
  under them moved an octave. `cross_staff.find_ottavas` now reads thin
  dashes, a hook turned up (`below=True`), a bracket with no hook that
  runs on to the next line, and tells "8va" from "8vb" by the last
  letter's ascender (`_letter_rise`), which decides whose a line between
  two systems is. Every hit was looked at on the page; render pages 5, 7
  and 10 checked. Every bracket is numbered by its staff
  (`postprocess._drop_renderer_traps`): MuseScore pairs a start with the
  next stop of its number on any staff and drew them at the wrong bars.
- Not read there: an "8va" over the LOWER staff (page 12, bars 328-343),
  a 2-dash "8vb" at a line's end (bar 244), and the words "(80a)",
  "(8m)", "17a" the engine left where a bracket now stands. Bars 149-160
  are drawn an octave lower than printed under their bracket (the
  engine's heads; not looked into).
- Still wrong there: "Poco piu mosso" reads "Poco mosso J :"; slurs run
  too long on pages 2 and 8.
- Voice timing changed 10 bars (113, 115, 117, 167, 171, 175, 340, 344,
  365, 376); 113, 115, 117, 340, 344 looked at, the rest not.
- "dedicado a..." and "transcribed by..." not written; bar 355 unconfirmed.

Abba conductor:
- Song names and tempos inside the medley FIXED (third session): “Mamma
  Mia” + q=136 at 55, q=96 at 101, “Fernando” at 103, “The winner takes
  it all” + q=120 at 142. A line in quotes is a song name
  (`partitura.song_name`); it and a tempo go to the first system below
  them. At 55 the name and tempo are drawn on one line and crowd the box.
  Render: `~/Downloads/converted/abba-conductor-song-names/`.
- "Shaker (Maracas ad lib.)" not read (smudged print). Short or long cues
  missed: "W.W.", "T.T.", "+Crn./Trp.", "Susp. Cymb. (soft mallets)", one
  long line on sheet 14.
- Arranger line drawn lower than printed, subtitle centred instead of left,
  recording notice and publisher lines not written.
- Dynamics are found only for kinds Audiveris read well once in the same
  book. Checked by eye on 12 of 14 sheets; cue placement on pages 1 and 6.
- From the brief: bar 4 top staff chord tied from bar 3, shaker beaming
  4+4+4+4, stray mark in drumset bar 1.
- Drumset: 13 bars whose values do not add up (83, 90, 101, 117, 138, 139,
  143, 145, 147, 169-172).

Other pieces:
- Abba Viola and Timpani (MS) FIXED (fourth session): whole notes the
  export dropped (a "?" bar at 127, bars 91-94 and 102 in Viola) are
  taken from homr when the bars either side agree
  (`cross_staff.fill_unread_run_from_homr`, one-staff parts only).
- Arik Einstein: the export writes `<divisions>0` on page 4; the page
  time-signature step crashed on it since the Danzon change and is
  guarded now. Bars 46-47 there still have no notes.
- Adele - Trumpet 1: bar 85 key change one bar late, bars 96-102 single
  rests where the page prints an 8-bar multirest; the export's second part
  ("Voice") is ignored. Bacchanale: composer and arranger lines overprint,
  "oboe cadenm".
- Take Five: page 1 renders badly in MuseScore (long beams across bars).
  Not looked into.
- Arik Einstein bar 63 bass note unchecked. Small OCR flaws: "nare Drum",
  "Bb". California Dreamin': arranger name is cut off in the scan itself.
- The app's own viewer has not been checked for credits, multirests or the
  part name.

Server:
- Railway picks Audiveris over homr because it reads only the first
  `<attributes>`. That code (`_select_engine`, `_rhythm_score`) is on
  `main` only: on `integrate` the service calls the shared
  `pipeline.finish`, and the replay shows server == bench on 27 pieces.
  So the bug goes away with the deploy; nothing more to fix here.
- Nothing from `integrate` is deployed.

Questions waiting for Ronen:
- When to merge `integrate` into `main` and deploy.
- What to do with `audio_spike/` (8.2 GB, uncommitted).
- Older: the "$60 a month" figure in `syncsheet-server/app/routers/admin.py`,
  the account-job conversion design, the app's 6-minute wait.

## The app's viewer is the judge (fifth session, 2026-11-30)

MuseScore renders are a comparison aid. What a user sees is the app's
viewer: its normaliser (`syncsheet/assets/osmd/verovio_render_layer.js`)
and then Verovio 6.3.0. `appview/appview.sh` runs both on the Mac and
reports Verovio's complaints, bars squeezed to a strip, and crashes. Run
it on a piece before calling it done. Found with it, and fixed in
`app/postprocess.py::_drop_renderer_traps` and `app/grand_staff.py`:

- A note written as a chord member of a rest (two-voice drum lines) crashes
  Verovio: Charles Aznavour - Percussion 1 could not be opened at all.
  The note now takes the rest's place.
- A slur end with no beginning is held by Verovio and joined to the next
  beginning: one drew a slur over twenty bars of Danzon. Loose slur ends
  and beginnings are dropped.
- Repeat-bar signs in a grand staff (above).

Still seen in the app view, not fixed:
- One-staff parts with a run of repeat signs draw correctly in the app
  (checked with a four-bar run): leave them as they are.
- Aladdin - Percussion 1 goes to the drum reader, and its trouble was
  the scan, not the signs: it was printed through a halftone screen, so
  every head is a sponge of pinholes and every stem a dotted line. The
  reader found 59 of about 330 heads. `drum_ink.mend_screened_ink` now
  repairs such a scan before reading (only when it has 12 or more
  pinholes per 10 000 ink pixels: clean print has under 6, Aladdin 69),
  and the two-bar sign search is wider (slashes up to 2 interlines
  apart, far dot up to 3 interlines into the next bar, a sign seen from
  one side pairs with the empty bar beside it, never at a line start).
  Strikes read 307 -> 680, two-bar signs filled 6 -> 16. Same change
  fixed four two-bar signs in Libertango and dropped three false signs
  in El Gato Montes; the other eleven cached drum parts read bar for
  bar as before.
  Marks were also landing early in any part with a stack split at a
  two-bar sign: `numbers_for_bars` could not make its count match the
  score and gave up ("road map: the bars written do not add up"). The
  writer now hands it the measures it wrote per stack (`wrote`).
  Aladdin's boxed 7, 15, 45, 53, 69, 77, 111 sit on their bars;
  Hallelujah's dynamics moved one bar to where the page has them;
  Libertango was then one bar long from bar 35 on: the "2" over a
  two-bar repeat sign at a line start was counted as a two-bar rest.
  A stack where the ink shows a repeat sign is no longer a multirest
  (`drum_grid.py`, "multirests that are repeat signs"). 142 measures
  now, p 17, mp 49, mf 57, f 73, pp 105 as printed. Its pp at bar 1 and
  mf at bar 33 are not placed at all (older gap).
  The mend also fills paper pieces of up to 10 pixels left inside a
  head (731 strikes). Measured and rejected: filling up to 20 turns
  x-heads into blobs; rejoining stems over more than 9 pixels (13, 17,
  21) invents notes, at 21 it breaks bars 1, 2 and 7 that read right.
  Still wrong in Aladdin: about half the bars do not add up (the count
  of such bars is NOT a quality measure, an empty bar adds up), boxed
  "24" reads as "2". Bar 8 lost its first head and one stem to the scan
  itself (the ink is not there), and the two-bar signs copy that bar
  into 10, 12 and 14. Bars 1, 2 and 7 are right and print the same
  music as 8's neighbours: a bar that fails could borrow from an
  identical-looking bar, not tried.
  El Cumbanchero - Bongos (270 pinholes) reads 0 bars: no systems found
  at all, not looked at.
- Charles Aznavour - Percussion 1 as the replay writes it is NOT what an
  upload gets. `tests/replay.py` runs with the chart-kind routing off
  (`routing=False`), so every drum part in the replay set goes down the
  melodic path and comes out as pitched junk (14 clef changes, empty
  bars). Routed the real way it is fine:
  `convert_any.py "results/convert/Charles Aznavour - Percussion 1" out.musicxml`
  says drum, confidence 0.75, reader `drum_grid.py --ink`, 309 bars read,
  0 that do not add up, and the app view draws all of it with no warning.
  Judge a drum part from `convert_any.py`, never from the replay output.
  The same holds for Aladdin - Percussion 1 above: check it routed before
  building a detector.
- Danzon bar 112 had an "8" bracket under one note where the page prints
  none: the export's own octave shifts (it moves no note for them) are
  now all dropped in piano parts, since brackets are read from the ink.
  Bar 139 carried each tie twice; a doubled tie is written once.

Sixth session additions (2026-11-30, later):
- Copyright: the engine files every line at a page's foot as `rights`
  (Danzon had "- 5 -", "~ 6", the publisher's town). `apply_page_text`
  now keeps only lines that read as a copyright notice, and none of the
  engine's once the page's own notice was read. Danzon carries its two
  printed lines and nothing else. Shem Tov's footer is NOT read: hand
  lettering with notes drawn across it, tesseract gives "CoPyeiGHTs Ari
  ie 2018"; no rule found, the file has no rights line.
- Danzon words "8m", "(8m)", "(80a)" in a bar that carries the bracket
  are dropped (`_OTTAVA_MISREAD`). Left: "17a" at bar 178 (the bracket
  starts at 179, one bar on) and "719c." at 194, not looked at.
- Tests: 133.

- REPLAY BASELINE MOVED, NOT BY CODE. Homebrew upgraded tesseract on
  this Mac to 5.5.5 at 18:52 on 2026-11-30 (a general `brew upgrade`,
  not run by this session). A replay after it differs from `replay9` in
  six pieces, and the SAME differences come out of the old commit
  `ecc677c` replayed now, so they are the new tesseract, not the code:
  Adele - Trombone 1 (MS) 126 -> 123 bars (last multirest read 4 where
  it read 7; the log says "multirest OCR disagreements: [(0, 8), (7, 4)]"),
  Abba Gold Clarinet 1 / Trombone 1 / Flugelhorn 1 / Trombone 1 (MS)
  ending numbers ("3." read as "2.", a "3." ending appearing).
  Which reading is right was NOT checked against the pages. The server
  image installs Debian's tesseract, a third version: number reading
  that flips with the OCR version needs a look (two readings that
  disagree should not be settled by whichever version is installed).
  New baseline: `replay10` in the session scratchpad (wiped on reboot).

- ONE-LINE PERCUSSION STAVES now convert (El Cumbanchero - Bongos,
  engine run allowed by Ronen 2026-11-30). Audiveris drops such a page
  at its scale step ("too high interline value of 239 pixels"): it has
  no distance between staff lines to measure. `audiveris_local.convert`
  now runs it a second time with
  `ProcessingSwitches.oneLineStaves=true` AND
  `Scale.defaultInterlineSpecification=<px>`; the switch alone changes
  nothing. The pixel size comes from the barlines of the failed run's
  binary image (`one_line_interline`: a one-line barline is four staff
  spaces tall; bongos 20.25, and it gives 15-19 on five-line pages, so
  it is only called after the engine has said "multi-line staves").
  The project is then rewritten so each `<one-line-staff>` is a
  five-line `<staff>` round the printed line (`widen_one_line_staves`),
  because the kind detector, drum reader and mark placers all look for
  `<staff>`. `drum_grid._signature_only` judges a one-line bar by the
  ink off the line (it was dropping bars 1 and 5 as "a time signature
  and nothing else").
  Result: 235 bars, 12 that do not add up (bars 2-12: the free opening
  and the first pattern bar), letters A-L placed, repeat signs written
  out. Notes sit on two staff positions because the heads are above
  and below the single line. The cached project in
  `results/convert/El Cumbanchero - Bongos/` is the new one; the old
  empty one is kept beside it as `.omr.bak`.
  Not done: the server's `/analyze-structure` still answers
  "one_line" (it calls `transcribe`, not `convert`).
- Tests: 134.

- Tesseract-version flips, checked against the pages and fixed:
  Adele - Trombone 1 (MS) prints a 7-bar rest (5.5.5 read "4"; the
  engine had 7). A lone digit the engine classified now stands when any
  tesseract mode gives it (`fix_multirests._read_number(believed=)`,
  used by both `read_counts_from_omr` and `fix_hbars` probe). Abba
  endings: an ending right after "1." is "2." whatever was read, a lone
  bracket read 3 or more is a triplet bracket, not an ending
  (`_ending_marks`). Clarinet 1 now has 1/2, 1/2 (was 1/7, 1/3).
  STILL DIFFERENT from before the upgrade, NOT checked against pages:
  Abba Flugelhorn 1 (a tempo mark moved from bar 55, a boxed "90"
  appeared), Abba Trombone 1 (MS) (a tempo 146 appeared), Adele
  Trombone 1 (MS) (where the first 3-bar rests fall around bars 17-21;
  bar count 126 is right again), Abba Gold Drum Set, Take Five, West
  Side Story ("poco a poco rit." now read right). Baseline: `replay14`.
- Tests: 135.

- The Abba differences, checked against the pages and fixed:
  - Tempo marks (`fix_hbars.detect_tempo_marks`): tesseract lists sparse
    text in no reading order, and the code took "the word before the
    number" as its "=". Flugelhorn 1 lost "= 136" at bar 55 (the "="
    came after the number); Trombone 1 (MS) got tempo 146 (the bar
    number at the margin, an accent's "=" 250 px away listed before
    it). Now: an "=" ending just left of the number (up to 2 il) and
    overlapping it in height. Centre distance is too strict: the note
    glyph read into "d=" makes that word tall (Alto Sax "= 100").
  - Boxed numbers: the boxed "90" in Flugelhorn 1 is right. Four more
    were missing there (70, 80, 135, 155). `chord_names.Names.boxes`
    looked for the frame's top side in single pixel rows, broken on a
    ragged scan: now over the line's thickness. `page_words._digit_text`
    called a figure wider than 0.715 of its height "two touching"; a
    bold "8" is 0.72 and box figures in the cache reach 0.76: limit now
    0.8. Flugelhorn 1 has every box 5..170; Clarinet 1 +5, Trombone 1
    +10, Aznavour +3. A frame holding an "=" (Brit Olam, "note = 67")
    is a metronome mark, not a bar number.
  - Boxed LETTERS (A, B, D, E, O, P in the Adele parts, D/E/I in Brit
    Olam) are read as digits by `boxed_numbers` ("0", "8", "5", "1"):
    harmless so far because they fail the bar-number check and the
    letters are placed by another route, but worth knowing.
  - Adele - Trombone 1 (MS), bars 30-47: NOT tesseract. `fix_structure`
    (bar-count repair, `anchor_repair`) inserted six empty bars on page 1
    the page does not print. It counts stacks from the Audiveris project
    while the notes are homr's, and reads margin bar numbers that drift.
    FIXED: it now inserts only when the margin-number drift equals the
    bar-count deficit ("confirmed"); otherwise nothing. Measured against
    the reference scores in `corpus/ref` (bar pattern match, scratch
    `refcmp.py`): Adele Trombone 1 (MS) 120 -> 126 of 126, Beethoven
    Violin 2 973 -> 948 bars (ref 949, match 940 -> 946), Flugelhorn 1
    (MS) 193 -> 170 bars (ref 170), Alto Sax 1,2 (MS) 175 -> 168 (ref
    168), Adele Alto Sax 1 (MS) 127 -> 125 (ref 124). ONE LOSS: Abba
    Trombone 1 (MS) 172 -> 171 bars (ref 172), a real bar near 116 the
    old rule put back by luck (it inserted 2 on a deficit of 1). No
    other piece changed. Running the step after the H-bar step instead
    was tried and is worse.
    The lost bar, looked at on the page (sheet 3, bars 102-118): the
    page prints bar 102, a 2-bar rest, two 5-bar rests, then a 2/4 bar
    with a "1" bar rest and a C bar with a "1" bar rest (14 silent
    bars). The output has 13: an empty bar 103 the page does not print
    before the 2-bar rest, and only one of the two single-bar rests
    round the 2/4 change. OPEN: the 2/4 bar is dropped by the notes'
    engine; the old insert hid it without putting it in the right place.
    FIXED (`fix_hbars.reconcile`): when the run of silent bars ends
    inside a rest, the silent bars the page prints right after it were
    lost with the rest's tail; they are put in too (not when the run
    already holds them). Trombone 1 (MS) now matches all 172 reference
    bars (173 bars: the empty bar 103 the page does not print is still
    there, OPEN). Alto Sax 1,2 (both), Clarinet 1 (171 of 171) and
    Adele Trumpet 1 (MS) each gained one matching bar; none got worse.
- Boxed bar numbers in drum parts (`drum_ink.settle_boxed_numbers`,
  called from `drum_grid`): several readings of each box with the frame
  rubbed out (the frame's sides read as a "1"), frames the first pass
  missed added from `page_words.boxed_numbers`, and the run of readings
  that rises in step with the bars kept. Charts whose numbers already
  rise in step are untouched. Checked on the pages: Aladdin reads all
  13 boxes (was "2" for 24, "10" for 104, "18" for 128, 61 and 87
  missing); Hallelujah opens with a 12-bar rest and box 13 over an
  8-bar rest, as printed (was 2 and 18), and gains box 77; Star Wars
  loses five false marks (plain and circled bar numbers 49, 50, 114,
  136, 262 read as "3"/"1"); Abba Drum Set gains 135. The other nine
  drum parts are byte-identical.
  `chord_names.Names.boxes` now tries one clean row for the frame's top
  first and the thick band only if that fails: the band alone lost
  boxes 30 and 45 in Abba Drum Set.
  Aladdin, two more (both FIXED): boxed 35 stands above a line of
  text, over 8 interlines above the staff; a rehearsal mark no system
  holds within 8 is now looked for up to 11 (`_locate_marks(far=True)`,
  rehearsal marks ONLY: with words it moved "cresc."/"rall." to the
  system below in ten melodic parts). The bar missing before "Gently"
  was a barline on the line of box 87 that the screened scan breaks
  into dots: `merged_bars` now looks for touched barlines on the
  mended ink. The rest there is 4 + 4 from bar 100, as printed. All 13
  boxes stand on their own bar numbers. The other 12 drum parts and
  all 27 replay pieces are unchanged by these two.
  OPEN, Abba Trombone 1 (MS) empty bar 103: `fix_hbars.reconcile` pads
  a bar before the 2-bar rest because a bar homr skipped earlier is put
  back only afterwards ("missing-bar graft" runs after "H-bar
  reconciliation"), so the rest's target index is one ahead of the
  file. Running the graft first was TRIED AND REJECTED (replay, against
  `corpus/ref`): the extra bar goes (172 bars) but a real one goes with
  it (match 172 -> 171), and Abba Trombone 1 (166 -> 164), Adele
  Trumpet 1 (MS) (114 -> 112), Alto Sax 1,2 (MS) and Beethoven Violin 2
  each lose matching bars; nothing gains. The graft's alignment needs
  the rests already in place. Still OPEN; the fix has to be inside
  `reconcile`, not in the step order.
  ALSO TRIED AND REJECTED: removing the next "?" filler bar when the
  graft puts a bar back. Same losses as the reorder, bar for bar. And
  the diagnosis behind it was wrong: bar 103 is NOT a "?" filler, it is
  homr's own whole-rest bar (type "whole", not measure="yes") that
  `reconcile` keeps as "a rest printed before the multirest" because
  the rest's marker stands one bar later. The "?" at bar 85 is a
  different, correct filler. Next step if taken up: count the page's
  bars 84-118 against the output one by one before touching code.
- Libertango "pp" (bar 1) and "mf" (bar 33), still OPEN, measured:
  Audiveris recorded nothing at either place (the "pp" is filed as
  lyrics ":= -"). `drum_grid._same_glyph` could find them from the
  chart's own "pp" (grade 0.689) and "mf" (0.509), but only glyphs
  graded 0.75 or more become templates, and the match at the two
  places is 0.669 and 0.612 against a threshold of 0.7. Lowering
  `_SURE_GRADE` to 0.5 alone finds neither and breaks Star Wars (two
  "ff" lost, three "pp" invented) and adds two "mf" to Take Five:
  REJECTED. Both numbers would have to drop together; not done without
  cropping every new hit in all 13 drum parts.
  Baseline: `replay22`; drum outputs scratch `ala/all_new9`.
- Tests: 137, plus `test_convert_any.py` (2).

- ROUTING, found by Ronen on 2026-12-01 (local service built from
  `integrate`): Shem Tov Levi - Electric Piano went to `partitura.py`
  (`chart kind: score (0.9)`: two staves per system), not the piano
  pipeline. Result: 2 parts, 270 bars, 1606 notes, no chord names,
  credits or multirests, against 1 part, 230 bars, 2077 notes, 142
  chord names from the pipeline. Every piano part went that way. The
  rule dates from 2026-11-17 (`19cc2be`). ALL the Shem Tov and Danzon
  work in this file was judged through `refinish.py` / `replay.py`,
  which run with routing OFF: the same trap as the drum parts, the
  other way round. FIXED in `chart_kind.kind`: every system one part
  of two staves, no percussion clef -> "melodic" (0.9). `--eval`
  35/35. NOT yet run through the service itself.
  Also: the upload will ask the user the kind (`/upload` already takes
  `kind`); brief for the web editor agent in
  `local_bench/BRIEF-upload-kind-for-web-editor.md`.
  RULE: before calling any piece good, check which reader an upload
  gets: `chart_kind.py "<work dir>"` or `convert_any.py --json`.

## Suggested order

1. Shem Tov page 4, the remaining misreads (110, 112, 122, 131-141).
2. Danzon: the "8va" over the lower staff, bars 149-160 an octave low,
   long slurs, "Poco piu mosso".
3. Copyright footers. The app-view leftovers listed above.
4. A device check of the multirest marker and credits in the app.
5. Ask about `main` and deploy.
