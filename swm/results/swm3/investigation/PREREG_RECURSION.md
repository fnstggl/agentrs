# Preregistration: does an evolved editor improve its own successor better than its frozen ancestor?

Written 2026-12-27 before any lineage 0-5 was started. Development lineage 100 (pilot) and 100-102 (tuning of fixed rules) are not part of the test.

**Question.** `Delta = S(edit(I(g-1), I(g-1))) - S(edit(I0, I(g-1)))` for generations 2 and 3. In generation 1 the live editor *is* I0 (asserted).

**Objects.** Improver, researcher and editor are one kind of learned network (`nested.Researcher`, 48 wide). A descendant is frozen and improves identical copies of six fresh R0 (three that construct learning rules, three that write specialists' weights) with 64 gradient steps each on practice problems nobody used before. Editors are then removed and the R0 are scored by `IndependentEvaluator` on unseen problems (held-out tables, held-out mechanisms, larger and deeper networks, longer training).

**S** = mean over both kinds of R0 of the relative loss reduction against the unimproved R0 on unseen targets.

**Held equal between arms:** recipient (digest checked), practice stream, number of gradient steps (96; a learned editor pays for its trials out of them), R0 copies, development problems, evaluator, harness, source.

**Arms:** live, live without memory, frozen I0, frozen I0 with the live editor's memory, I0 under another name, tuned AdamW (ordinary extra practice and best known fixed change), search over three fixed rates, search over three random rules, no edit.

**Test.** Unit = lineage (6). Per lineage the mean over generations 2 and 3. SUPPORTED if the 95% t interval of Delta is above 0 and the mean is at least 0.005; UNSUPPORTED if the upper end is below 0.005; else INCONCLUSIVE. If live is reliably worse than any arm that learned nothing (tuned AdamW, search, random, no edit), a positive Delta is reported as INCONCLUSIVE for "useful recursion". Code: `evidence.claim_recursive`.

**Falsifiers built in.** I0 under another name must give bit-identical descendants and scores; an edit that changes nothing gets no credit; a missing arm, lineage or generation blocks the claim.

**What this cannot show.** The representation (22k-number controller of a 12-number update expression), the practice distribution and the editing procedure are human-made and fixed. A positive result would mean that experience makes this controller a better trainer of its own kind, not open-ended self-improvement.

## Amendments before any confirmatory lineage (2026-12-27)

1. **Editor credit (R000005/F15).** The contrast above mixes the evolved editor with its memory; it is kept and named so. A second claim is registered: evolved against frozen editor *at equal memory*, mean of (live without memory - frozen I0) and (live - frozen I0 with the live memory) over generations 2-3, unit lineage, same margin. Both strata are reported. No credit if the two editors acted alike in any pair or if either stratum points the other way. Code: `evidence.claim_editor`; a memory-only fixture must fail it.
2. **Isolation (R000005/F14).** A trial on a weight-writing recipient leaked into its final training. Repaired; start weights are compared bit by bit.
3. The renamed editor must reproduce the scores of both kinds of recipients, and every recipient's scores are stored separately.
4. Evaluator names have two parts: procedure (equal in all lineages) and targets (different in all lineages).
5. **The first editor.** In the development pilot (lineage 100, generation 1) I0, after 240 practice steps of which about 29 were spent on improving researchers, damaged its own copy (network training 0.854 -> 0.911 on unseen targets) while tuned AdamW did not (0.856). Lineages will not start before a development run shows a preparation of I0 that makes it a competent editor of both young and mature recipients. The preparation is chosen on development lineages 100-102 and written down here before lineage 0 starts.

## Amendment 6 (A40 worker, 2026-12-27 08:05 UTC): the experiment on the batched engine, written before any lineage on it was started

Reason: on the GPU 8 lineages with 10 arms run side by side, so the number of units can be raised from 6 to 48. The old code path (`recursion.py`) is not used for the test any more; no lineage was ever run on it.

- **Objects.** Editors: 48 wide, 22524 numbers. Recipients R0: 24 wide, per lineage three untrained and one mature (128 practice steps under tuned AdamW, one origin per lineage). Networks: family `wide` (1-3 hidden layers of 8-32 units, two activations, 32 or 64 steps + 16, individual scales, 32-256 rows, 25% of them kept out for early stopping by everybody).
- **Arms, one batch, common randomness:** live, live_nomem, frozen0, frozen0_mem, renamed0, adamw (tuned), searched (best of 200+ fixed editing rules, chosen on practice recipients), random; and two lines of their own with the same total cost: line0 (I0 edits its own line for ever), lineS (the searched rule edits its own line for ever).
- **Data.** Practice: pool `practice`. Judging of lineages: pool `unseen` only, 512 problems per lineage in 4 settings, different ones for each lineage. `unseen` holds tables and kinds of functions nobody practises on; they are the same tables and kinds as in `develop`, with other rows and newly drawn functions, so choices made on `develop` could have adapted to these kinds. No experiment has read `unseen` so far. The sealed split `final` stays closed. Choice of the preparation: pools `near` and `develop`, seeds 100 and up; development lineages 48-55 on `develop`.
- **First editor.** All lineages get an I0 of their own seed (0-47), prepared the same way. The preparation (share of editing practice, step size, number of steps) is the one that on development seeds gives the best median of (young + mature) recipients. Condition for starting: this median is not worse than tuned AdamW on both kinds. It is filled in below before lineage 0.
- **Learning signal.** Meta-gradients of practice are limited per network and chunk (`engine.Guard`), equally for all arms; judging never uses it.
- **Unit and test.** Unit = lineage, n = 48, one analysis after all have finished, none before. Primary: evolved against frozen editor at equal memory, mean of both strata over generations 2 and 3, 95% t interval, margin 0.005, no credit if a stratum points the other way (`experiments/swm3/fleet/verify_lineages.py`, which reads only raw rows and refuses incomplete, exchanged or idle edits; tested on made-up records with known truth). Secondary, reported whatever they say: live against every other arm, live against both constant-editor lines at the last generation, I3 against I0 as improver and as researcher.
- **Reading.** Better than the frozen ancestor but not better than `searched` or lineS = "the editor improved, but self-editing is not yet a useful way to spend the compute"; this will be said in the same sentence.

## Amendment 7 (A40 worker, 2026-12-27 09:05 UTC, before any lineage): after review R000007/F22 and an independent read-only audit of the code

It replaces amendment 6 where they differ. Code: `lineages.py`, `verify_lineages.py`, `opponents_line.py`, `banks.py`.

1. **Two questions instead of one.** I1 and I2 have practised longer than I0, so "better than the frozen ancestor" can mean "practised more". New arm ``practised``: an editor that started as the same I0 and had exactly as many further practice steps, all given by the best fixed rule (it is the current member of lineS), edits the live line's recipient. The arm ``random`` is dropped.
   - A. Evolved against frozen editor: live - frozen0.
   - B. Self-edited against equally practised editor: live - practised.
   - C. The line itself: I3 against I0 as improver. "No edit" is the worth of the recipient before the edit and needs no arm of its own.
   - D. Use: live line against lineS at the last generation (same total cost).
2. **Conclusions, fixed in the reader** (`conclusion`), each needs the ones before: A not supported = no recursive improvement shown; A without C = no recursive improvement (the evolved editor only harms less); A and C without B = better editor through more practice; A, B and C without D = recursive improvement, not yet a useful way to spend the compute; all four = recursive improvement also against the best fixed rule. SUPPORTED means the 95% t interval over 48 lineages lies above 0 and the mean is at least 0.005. A and B: mean of generations 2 and 3.
3. **Memory.** Nobody carries a state from one edit to the next in the arms above, because no editor ever practised with a state handed over. Two side arms get it (live_mem, frozen0_mem: the state live had after its last edit); reported, not part of a conclusion.
4. **Worth.** Four recipients per lineage, now two untrained and two mature, all four count the same: relative loss reduction against the recipient before the edit, mean over the four.
5. **Problems.** The pool `unseen` is not used. New bank `bank_lineage` (26624 problems of the held-out tables and kinds of functions): every lineage owns 512 that no other lineage and no other experiment gets; only judging rows that are new count. The 22 tables and kinds are those of `develop`; claims are about these.
6. **Settings.** The order of practice tasks and the depths, lengths and widths of the judging networks are drawn anew for every group of eight lineages (and the practice for every generation), so that 48 lineages do not share one draw. Lineages of a group share them.
7. **Opponents** are chosen for this very job: 50 fixed rules train development improvers (seeds from 100) for M steps on the same mixture; best AdamW step size with and without decay, and best of all (`opponents_line.py`).
8. **Editor's lesson.** Besides the independent result of the edited researcher, its practice losses along the edit teach the editor (`World.along` = 10, ledger G4). `Guard`'s extra loss teaches but is not part of any reported loss. The same for all arms; both never used in judging.
9. **One analysis.** The runner prints no scores; a finished file is never made again; the reader gives a verdict only for exactly lineages 0-47, each once, from files with one manifest. One generation of one file is replayed from the stored weights.
10. **Still to be filled in before lineage 0:** preparation of I0 (share of editing, step size, steps, digest), M, digest of the bank and of the chosen rules. Recipients R0 practise 32 steps with 8 problems each; three generations.

## Amendment 8 (A40 worker, 2026-12-27 09:59 UTC, before any lineage): after review R000008/F24 and F25

1. **Settings.** The judging networks have a fixed balanced grid, the same for every lineage: 80 problems for each depth (1, 2, 3 hidden layers) and length (32, 64 steps), 480 per lineage (replaces the drawn settings and the 512 of amendment 7, items 5 and 6). The order of practice tasks is still drawn anew for every group of eight lineages and every generation.
2. **Two kinds of units.** Every contrast is given over 48 lineages (true for the practice schedules drawn here) and over the 6 groups (t interval and all 64 sign changes of whole groups; also for other schedules). The conclusion says which of the two it rests on.
3. **Sustained or not.** Between questions C and B comes a new one: do the edits of generations 2 and 3 beat no edit (interval above 0)? If not, the conclusion is "gain not sustained", whatever I3 against I0 says. Generation 1 is reported separately.
4. **The start is checked like everything else.** Every file's start (R0 and I0 with all losses) is computed a second time from the stored weights in another process; the reader compares the digest. At least one later generation is replayed. One editor and one recipient have one set of updates, one result and one loss in all generations.
5. **Roster.** Settings, the first editors, recipients and problem numbers of lineages 0-47 are written to `manifests/lineages.json` and committed before lineage 0; runner and reader refuse anything else.

## Amendment 9 (A40 worker, 2026-12-27 10:58 UTC, before any lineage): after review R000009

1. **First sight (F26).** What an editor sees before its first step belongs to the editor and passes through every wrapper; a wrapper without the flag stops with an error. The mixed rows of the lineages and the probe had lost it. No lineage had run.
2. **Replays (F27).** Replaces the last sentence of amendment 8, item 4: the start AND every generation of every file are computed again in another process. A replay is bound to its file, generation, lineages, parents and code (engine, runner, preparation), and its digest is taken from the record as the reader finds it. Losses changed after the replay are refused.
3. **What a sentence rests on (F27).** "Holds for other practice schedules" needs the interval over groups above 0 for every contrast that the sentence names, the lead over the best rule's own line included.
4. **Updates (F28).** Judging lengths 32 and 64 are 48 and 80 updates per network. Every record holds the updates of every arm for edits and for judging; arms with different numbers are refused. The report gives, per lineage and arm, what it took to make the last descendant (preparation, edits, share of the search, second line) and, separately, what it took to know (judging).
5. **Signal of the editors.** Whether the loss at the end of an edit takes part in their lesson (`World.end`) is decided by the development runs e50 and f50 (ledger G8) and is written into the roster before lineage 0.

## Amendment 10 (A40 worker, 2026-12-27 11:34 UTC, before any lineage): after review R000010

1. **Nothing is judged before the gate (F29).** The runner compares settings, first editors, recipients and problem numbers of the shard with the committed roster, then takes its lineages: one file each under `manifests/taken/`, made only if it is not there, whatever the name of the run and the output folder. A run goes on only if it holds its lineages and its weights on disk are those of its record. A run that dies after taking its lineages and before its first record leaves them spent.
2. **Net gain and repeated improvement (F30).** The registered mean over generations 2 and 3 stays and is called net gain. New: each of the two generations separately, against no edit, against the frozen and against the equally practised editor. "Recursive improvement" needs all six intervals above 0; otherwise the sentence is "net gain by self-editing, not shown to repeat". The claim for other practice schedules needs all six over groups too.
3. **An open comparison is not a tie (F30).** If the lead over the line of the best fixed rule is inconclusive, the sentence says that it stays open; "below the margin" is said only if the whole interval is.
4. **Bills (F31).** One counter sits where updates happen; every bill must add up to it, in the record of each generation and in the search of the opponents, which counts the judging of every candidate, rejected ones too. The report separates deployment (generation by generation), what must exist before, and everything the experiment made with judging, padding and replays.

## Amendment 11 (A40 worker, 2026-12-27 12:43 UTC, before any lineage): after review R000011

1. **A replay checks first and computes afterwards (F32).** Only the start and recorded generations can be replayed. Settings, source, roster, reservation, first editors, recipients, problem numbers and all stored parents that were asked for are compared with the record before anything is judged; one difference stops the whole call.
2. **Receipts (F34).** Every try at a generation, by a run or a replay, writes its own receipt before its first update and closes it with the updates it made. The reader wants for each generation exactly one stored try and at least one finished replay; every finished try must have made exactly as many updates as the generation, an interrupted one is charged what it made, a killed one in full. A replay that came out differently is not outvoted by others.
3. **An interrupted start** (replaces the last sentence of amendment 10, item 1): the reservation and an empty record are written before the start is judged, so the same run goes on with its own lineages. No other run can.
4. **Margin.** It stays at 0.005. Ledger G11 shows that this is about the worth of the whole preparation of an editor. If editor, recipients or length of the edits are changed for this reason, that happens on development seeds, before the roster, with the numbers written here.

## Amendment 12 (A40 worker, 2026-12-27 13:42 UTC, before any lineage): after review R000012 and ledger G14

1. **Own recipients (F35).** The registered lineages have their own untrained recipients, mature recipients of new origins (new cache), practice streams for both kinds of edits and practice schedules, none of which any pilot, rehearsal or positive control has drawn. The number of a lineage only indexes its judging problems. Runner and reader refuse recipients of the trial lineages; the runner also refuses any shared origin, stream or schedule. The schedule of the 32-step edits of R0, which was one for all lineages, is now drawn for every group of eight.
2. **Inputs of practice (F36).** Digests of the practice problems as loaded, and of the researchers one practises on with their order and the settings of their controllers, are part of the committed manifest and are compared before a start, a continuation, a replay and in the reading.
3. **Weights.** Lineages start from the last weights of a preparation whose step size has gone to zero, not from a running mean (q8: 0.0013 better on both ages, development).
4. **Lessons.** Several recipients per editing step (ledger G14), the same number and the same length of practice edits in the preparation, in every arm of every generation and in the search of the fixed rules; written into the manifest.
