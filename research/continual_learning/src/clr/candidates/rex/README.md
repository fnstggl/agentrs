# clr.candidates.rex — REX-0 and REX-C (implemented by IMPL-A; designed by SYN-SIMPLE; scored by EVAL-P5)

IMPL-A designed neither architecture and does not score it. This package implements `reviews/R3/SYN-SIMPLE/DESIGN.md`
(§1 architecture and operator, §3 byte rule, §4 modes, §6 plan) with the Round-4 changes of
`reviews/R4/ADV-FAIR_on_REX.md` and `reviews/R4/ADV-EMP_on_REX.md` (forwarded by the coordinator with four explicit
items). The prototype `reviews/R3/SYN-SIMPLE/checks/rex2.py` was read, never imported. Every number here is
[EMP-ours, dev seed, implementer smoke check, unregistered], not a result.

## Factories (evalx `factory(public_spec, **kwargs)`)

| factory | arm | gate | detector | K_max policy |
|---|---|---|---|---|
| `clr.candidates.rex:build_rex0` | **REX-0, main** | repaired | — | — |
| `clr.candidates.rex:build_rexc` | **REX-C (readout library + change detector), separately named arm** | repaired | repaired | refuse |
| `clr.candidates.rex:build_rex0_design` | REX-0, faithful design gate | design | — | — |
| `clr.candidates.rex:build_rexc_design` | REX-C, faithful design components | design | design | evict |

Each component is also selectable individually: `gate="repaired"|"design"|"off"` (`off` = ADV-EMP §5 arm (b)),
`detector="repaired"|"design"`, `kmax_policy="refuse"|"evict"`. Sizing: `budget_bytes` (default B* = 1 MiB) → H, psi,
skip, K_max, M by the §3 rule (below); `H`, `M`, `K_max`, `psi` override it. Tuning knobs (design §5 grid): `lr`
{1e-3, 3e-3}, `steps` {1, 4}, `lam_phi` {0.1, 10}; fixed: `lam_x = 1e-8`, `commit_every = 50`, `val_mod = 5`,
`gate_rel = 0.10`, `gate_bins = 8`, `w = 4`, `kappa = 0.5`, `h = 5` (per row), `consec = 2`, `max_rejects = 10`.

## Module map

`readout.py` (exact per-context ridge statistics, packed persistence, eager solve so prediction never mutates state,
weighted exact LOO, exact retraction, recorded Cholesky retries); `archive.py` (stratified reservoir = Vitter R with one
stratum, HT weights, validation slice, re-tagging, optional w^A); `learner.py` (`REXLearner`, §3 byte rule, gate
variants, REX-C detector variants, factories).

## Round-4 changes (each implemented and tested)

1. **Commit gate (ADV-EMP O1; coordinator item 1).** The design gate agreed with the sign of the true fresh-sample
   effect in only 21-92% of attempts; the 8 arrival bins with a 10% tolerance caused most rejections. Implemented:
   - `gate="design"` (faithful, `*_design` factories): old = the CURRENT deployed statistics (exact stream sums; each
     validation row's LOO weight is w^A = 1 if streamed since the last commit, else its HT weight at that commit),
     candidate = HT rebuild from the archive; accept iff mean LOO does not increase AND every one of 8 equal-count
     arrival bins has candidate <= 1.10 x old.
   - `gate="repaired"` (main arms): SYMMETRIC (old and candidate both rebuilt from the archive with the same HT weights,
     removing the n/M leverage asymmetry at small archives) and ONE aggregate held-out test (mean exact LOO on V does
     not increase); no per-bin veto.
   - `gate="off"`: every candidate accepted (ablation).
   Test: a destructive candidate (dead last hidden layer) is rejected by both gates and accepted by `off`.
2. **Held-out validation slice (ADV-FAIR O4).** Rows with arrival index = 0 (mod 5) never enter an encoder gradient
   step — neither from the archive nor at arrival (the design's step 4 trained on all incoming rows). Test: a spy on
   the encoder's forward pass sees no validation row in 40 events.
3. **REX-C detector (ADV-EMP O2; coordinator item 2): spawns only on repeated, calibrated, same-input conflict.**
   `detector="repaired"`: sigma^2 = prequential EMA FROZEN while the CUSUM is positive, floored by the context's
   long-run in-sample residual; spawn requires CUSUM > h on >= 2 consecutive events AND the same-input conflict test
   (candidate revision R1): the inputs of the events since the CUSUM run start lie inside the archived support of the
   current context (its past rows only; >= 50% of window rows within 2x the median nearest-neighbour distance in
   standardised feature space) and a local readout fitted on them (anchored at W_cur) contradicts the archived targets
   there (MSE > 2x the cumulative readout's and by more than sigma^2). New-but-compatible data (new input region, a new
   task of the same function) is not a conflict. `detector="design"`: prequential-EMA sigma^2, spawn as soon as the
   CUSUM exceeds h, no conflict test (the prototype's reading of §1.3 step 2).
4. **K_max (coordinator item 2): an over-capacity regime must not overwrite another regime's readout.**
   `kmax_policy="refuse"` (repaired): when the library is full and a conflict is confirmed, the events absorbed during
   the detection delay are retracted from the current readout (exact in arithmetic, float64 tolerance), their archived
   rows are moved to an overflow tag that no rebuild and no replay step reads, and subsequent events are absorbed by
   NO readout (counted `unabsorbed_events`; never learned by a readout = potential irreversible loss of that regime)
   until an existing readout explains the data again (MSE <= 2x its stable noise EMA on 2 consecutive events).
   Test: on E-B6 ABC with K_max = 2 both readouts stay bit-identical from the refusal to the end. `"evict"` (design):
   LRU merge-eviction into the nearest context, logged as an irreversible loss.
5. **Budget rule (ADV-EMP O3; coordinator item 3).** The fallback H = 8 keeps the linear skip (drops psi only) at every
   budget; REX-C's K_max is non-decreasing in B (running max of the design formula over an absolute budget grid
   2^(j/16) from 8 KiB to B; when those readouts do not fit beside the design H just after an H jump, H yields to the
   largest smaller width that fits — K never falls). Tested over 16 KiB-8 MiB for 5 family shapes.
6. **Honest state and bytes (ADV-FAIR O1; coordinator item 4).** `state_dict` holds everything needed for bitwise
   continuation: working encoder, Adam moments AND step, deployed snapshot, psi arrays, Lambda, every readout (packed A,
   B, W, counters, noise EMA), the archive with stratum counters (+ w^A for the design gate), the numpy PCG64 state, the
   REX-C detector (S, run start, consecutive count, re-activation counts, raw-row window, overflow flag), the bounded
   manifest + chain digest. Tests: fresh-process save -> load -> predict -> continue bitwise; reloaded learner continues
   with an identical state digest. The §3 formula reserves F = 5.4 KB + 32 KB for the measured serialisation overhead
   (~24 KB: zip headers, per-array digests, JSON tree), so the SAVED FILE fits the budget (tested at 96 KiB; evalx
   smoke at 1 MiB: 1,030,960 B).
7. **Compute accounting (ADV-FAIR O2).** `train_flops` counts encoder steps, readout accumulation, every solve, REX-C
   window solves and conflict tests, commit re-encoding/rebuilds and LOO.

## Other deviations from the design, and why

- `w^A` is stored only for the design gate (the repaired gate never reads it).
- The commit manifest keeps the last 16 entries + a chain digest (design: 256 entries, ~51 KB, which its own F = 5.4 KB
  cannot hold). The torch generator state is not persisted: it is used only to initialise E_w and never again.
- The integrity manifest declares only immutable units (psi, Lambda). E_v changes at every commit, so it cannot be an
  evaluator "unchanged since registration" unit; its sha256 is checked against the version manifest in
  `integrity_manifest()["deployed_matches_manifest"]` and diagnostics.
- REX-C serves the current context one-hot (the design: "in practice one-hot on the current context"); a context is
  tested only after >= 4 events and kappa, h are per row (the prototype's units; the design left them unstated).
- After a merge-eviction (`evict`), the evicted slot's encoder head is not re-initialised.
- Cholesky failures retry with the small-precision blocks x10 and are counted (`solve_failures`), never hidden.
- Not built: the protected set P / KKT solve (G4, P3e), the DER++ ablation (PX2), the psi / skip ablations (PX3 — but
  `psi=False` and `skip=False` kwargs exist), REX-v0 frozen arm (use `commit_every=0`), predict-time context posterior
  mixing.

## Guarantees implemented, with scope

G1 exact cumulative weighted ridge on pinned features between commits (float64 tolerance; after a commit the statistics
are HT archive estimates — exact w.r.t. full history only while the archive holds every row). G2 deployed encoder and
psi bit-identical between commits (E_v never receives a gradient step; digest per version). G3 is a statistical
statement about the validation slice only (repaired: one aggregate test; adaptively reused holdout). G5 save -> kill ->
fresh process -> load reproduces predictions bitwise under the same environment and training continues identically
(tested). No per-capability retention, no structural guarantee off a protected set.

## Dev smoke checks

`smoke_out/SUMMARY.md` (dev seed 0, unregistered, `python -m clr.candidates.vcen.smoke`, clr.evalx with kill/restart):
E-B4 calib REX-0 final 0.602, forgetting mean 0.016, restart bitwise, file 1,030,960 B at B* = 1 MiB; E-B6 calib
REX-C current-regime 0.969 (design variant 0.967). In-process dev checks during implementation: the prototype-reading
conflict test compared the window with its own archived rows (0 spawns on E-B6) and sigma^2 = in-sample residual alone
made a young context spawn 13 times; both fixed before the runs above. E-B3 (n_train 128, dev seed 6) REX-C: 0 spawns.
