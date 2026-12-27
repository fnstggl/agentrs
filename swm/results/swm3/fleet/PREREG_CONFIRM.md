# Preregistration: do trained researchers construct better training rules than the best fixed one, by observing?

Written 2026-12-27 09:00 UTC, before the confirmation seeds were trained and before any experiment read the bank `bank_confirm`.

**Object.** A researcher is a recurrent controller (48 wide, 22524 numbers, random start) that writes a 12-number update rule per tensor every 8 steps while a fresh small network trains. It is trained only by the independent loss of the networks its rules trained (meta-gradient, 256 practice steps, step size 0.01 with warm-up and linear decay, `engine.Guard` 0.3 / 0.1). The step size, length and guard were chosen on seeds 0-31 with the pools `near` and `develop` (`RESULTS.md`).

**Units.** 64 new seeds, 1000-1063. Every seed has its own start weights and its own practice problems. It is judged on 480 problems that no other seed and no other test gets, 80 for each depth (1, 2, 3 hidden layers) and length (32, 64 steps) of the networks (`banks.py`; tables and kinds of functions nobody practised on, though they are the same 22 tables and kinds as in `develop`). Only judging rows that are new count.

**Everybody is judged on the same problems:** the researcher with its last weights; itself before practice; itself shown the training of another problem; a researcher of the same seed, same practice, that never observed anything but time, horizon and kind of tensor (trained that way, not masked afterwards); tuned AdamW (0.005); the best of 393 fixed rules; nine AdamW step sizes, of which the best is picked for every unit with knowledge of the result.

**Claims**, 95% t interval over 64 seeds, margin 0.005 (loss relative to the start):
1. Primary, both needed: better than the searched fixed rule AND better than the researcher that never observed. Only the first = "a better schedule or rule, use of observation not shown".
2. Secondary, reported whatever they say: against AdamW in hindsight, against itself before practice; the lead over the searched rule that remains when it is shown another problem's training ("nothing left" only if the whole interval lies within +-0.005); the primary contrast with the 22 tables and kinds as units.

Both primary contrasts are also given with the 22 tables and kinds as units.

**Changed at 09:59 UTC after review R000008/F23, before the seeds were trained and before any look:** 480 problems in a fixed grid of settings instead of 512 in drawn ones; the manifest binds the exact seeds and recipe, every tensor of the bank with the mask of new rows, the allotted problem numbers in their order, the origins, both fixed rules and all files the runner uses; the reader compares numbers and origins with it; a bank can be looked at once, whatever the name of the test (`manifests/looks.json`).

**Procedure.** `confirm.py freeze` writes the manifest (checkpoint digests, seeds, sight, bank digest, rules, digests of engine and runner) into `manifests/`, which is committed before `confirm.py run`. The run refuses any difference and a second look. The reader (`confirm.py report`) uses numpy and json only and refuses aliased or missing controls, shared problems, other draws between arms and shorter grids (`tests/swm2/fleet/test_confirm.py`).

**What a positive result would not show:** transfer to other architectures than small dense networks, lower all-in cost than tuning a rule, anything about recursion. The form of the update expression and the practice distribution are human-made.

**Correction after the look, 2026-12-27 10:58 UTC (review R000009/F28). Nothing above is changed; r1 stays spent.**
- **Updates.** "32 and 64 steps" are the nominal lengths that a controller is told. Every network, of every arm, received 16 more: 48 and 80 updates (`engine.updates`), also where an earlier checkpoint was kept in the end. All arms had the same number, so the differences between them stand; every statement about the budget must say 48 and 80.
- **What the look cost:** 64 seeds x 480 problems x 15 arms x 64 updates on average = 29.5 million updates of small networks. Making the researchers took 17.0 million (64 seeds, 256 practice steps), and as much again for the blind ones; the searched rule took 393 tries.
- **One look.** A new output folder would have allowed the same manifest a second time. That did not happen (`manifests/looks.json`, one record of results); from now on a spent bank is refused before anything else is read. The runner that took the look is the one of commit `527171e5a`.
- **Times.** Several times in these files were written from memory and were up to 22 minutes late (this correction 11:05, amendments 8 and 9 of the recursion test 10:10 and 11:20, the look 10:27, ENGINE.md 10:10). They now carry the times of commits and result files. The order is unchanged: manifest committed 10:18, result written 10:21:55.
