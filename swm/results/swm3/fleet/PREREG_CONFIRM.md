# Preregistration: do trained researchers construct better training rules than the best fixed one, by observing?

Written 2026-12-27 09:00 UTC, before the confirmation seeds were trained and before any experiment read the bank `bank_confirm`.

**Object.** A researcher is a recurrent controller (48 wide, 22524 numbers, random start) that writes a 12-number update rule per tensor every 8 steps while a fresh small network trains. It is trained only by the independent loss of the networks its rules trained (meta-gradient, 256 practice steps, step size 0.01 with warm-up and linear decay, `engine.Guard` 0.3 / 0.1). The step size, length and guard were chosen on seeds 0-31 with the pools `near` and `develop` (`RESULTS.md`).

**Units.** 64 new seeds, 1000-1063. Every seed has its own start weights and its own practice problems. It is judged on 480 problems that no other seed and no other test gets, 80 for each depth (1, 2, 3 hidden layers) and length (32, 64 steps) of the networks (`banks.py`; tables and kinds of functions nobody practised on, though they are the same 22 tables and kinds as in `develop`). Only judging rows that are new count.

**Everybody is judged on the same problems:** the researcher with its last weights; itself before practice; itself shown the training of another problem; a researcher of the same seed, same practice, that never observed anything but time, horizon and kind of tensor (trained that way, not masked afterwards); tuned AdamW (0.005); the best of 393 fixed rules; nine AdamW step sizes, of which the best is picked for every unit with knowledge of the result.

**Claims**, 95% t interval over 64 seeds, margin 0.005 (loss relative to the start):
1. Primary, both needed: better than the searched fixed rule AND better than the researcher that never observed. Only the first = "a better schedule or rule, use of observation not shown".
2. Secondary, reported whatever they say: against AdamW in hindsight, against itself before practice; the lead over the searched rule that remains when it is shown another problem's training ("nothing left" only if the whole interval lies within +-0.005); the primary contrast with the 22 tables and kinds as units.

Both primary contrasts are also given with the 22 tables and kinds as units.

**Changed at 10:00 UTC after review R000008/F23, before the seeds were trained and before any look:** 480 problems in a fixed grid of settings instead of 512 in drawn ones; the manifest binds the exact seeds and recipe, every tensor of the bank with the mask of new rows, the allotted problem numbers in their order, the origins, both fixed rules and all files the runner uses; the reader compares numbers and origins with it; a bank can be looked at once, whatever the name of the test (`manifests/looks.json`).

**Procedure.** `confirm.py freeze` writes the manifest (checkpoint digests, seeds, sight, bank digest, rules, digests of engine and runner) into `manifests/`, which is committed before `confirm.py run`. The run refuses any difference and a second look. The reader (`confirm.py report`) uses numpy and json only and refuses aliased or missing controls, shared problems, other draws between arms and shorter grids (`tests/swm2/fleet/test_confirm.py`).

**What a positive result would not show:** transfer to other architectures than small dense networks, lower all-in cost than tuning a rule, anything about recursion. The form of the update expression and the practice distribution are human-made.
