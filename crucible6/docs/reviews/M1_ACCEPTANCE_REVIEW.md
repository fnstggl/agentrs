# Crucible 6.0 — independent review of the M1 engineering acceptance evidence (E1, E2, E6, E10, E12)

Reviewer: workstream R. Date: 2026-12-06. Scope: the evidence produced by workstream N with the preregistered
procedures `crucible6/evidence/PROCEDURES.md` at `c6/n b30608a42` (sha256 `a461a9f5...9e25`, pinned in
ACCEPTANCE_MANIFEST by `b84eff9d3`), evidence records `crucible6/evidence/<ID>.json` at `c6/n d76f7407f`, raw outputs
`/workspace/crucible6-runs/acceptance/<ID>/2026120*-b30608a42/`. Nothing in N's records was taken on trust: every
manifest was re-hashed, every criterion recomputed from the raw files, a random ~10% of units per E-id re-executed
from a fresh clone, and the procedures were probed for ways to pass without the property holding.

Environment: CPUs 96-103 only, no GPU, `/workspace/venvs/crucible/bin/python`. Fresh clone:
`git clone --shared /workspace/agentrs /workspace/crucible6-work/tmp-r`, `git checkout b30608a42` (clean). Raw
directories were copied to `/workspace/crucible6-work/tmp-r-data/` before any store was opened (the originals were
only read). Scripts and outputs: `crucible6/docs/reviews/m1_acceptance_evidence/`.

## Verdicts

| E-id | N's verdict | Review verdict |
|---|---|---|
| E1 | PASS | **confirm with scope limits** |
| E2 | PASS | **confirm** (scope notes) |
| E6 | FAIL | **confirm (FAIL)** |
| E10 | PASS | **confirm with scope limits** (M1 reinterpretation of E10, not E10 as specified) |
| E12 | PASS | **confirm with scope limits** |

No reject. The process was sound: procedures and numeric criteria were committed (05:10:32) and registered
(05:11:09) before the first evidence run (05:15:12); the tree was clean at `b30608a42`; one evidence run per E-id
exists in the raw root (pilots only on seeds >= 9,000,000 at an earlier commit); records equal the raw `result.json`
criteria and metrics field for field.

---------------------------------------------------------------------------------------------------------------------

## (1) Manifests

`sha256sum -c SHA256SUMS` in every evidence directory: **all OK** (E1 8,323 files / 42,866,048 B; E2 6 / 167,634;
E6 7 / 1,472,507; E10 172 / 12,849,685; E12 7,185 / 23,527,837). File counts, byte totals and the sha256 of each
`SHA256SUMS` equal the values committed in the records (`raw.n_files`, `raw.bytes`, `raw.sha256sums_sha256`).
PROCEDURES.md at `b30608a42` hashes to the pinned `a461a9f54a91...9e25`.

## (2) Criteria recomputed from the raw files

* **E1** (`worlds.jsonl`, 13 units): every per-unit check true (restore 21/21 or 11/11 checkpoints with world and
  learner blobs; full + segment replay equal; fresh-process continuation actions and final hash equal; jaxb replay
  equal; counterfactual fork diverges at fork tick + 1 with the parent unchanged; replicate fork equal; forged log
  caught at forged tick + 1, `tick_hash`, or at the chunk end for the trace-1 long run). Independently, with the
  stores themselves (`e1_verify.py`): all 13 `live`, 13 `live.cf` and 13 `live.rep` runs pass `RunStore.verify()`
  (44,000 live ticks replayed; 24,000 tick hashes); every checkpoint blob hashes to its record; each `forged` log
  differs from `live` in exactly 1 action and is rejected at the recorded tick.
* **E2** (`runs.jsonl`, `power.jsonl`): 55 worlds (30/10/10/5), 110 runs x 2,000 ticks, 0 violations of all 23
  checks; every E2.C5 coverage total recomputed and above its minimum (lowest margins: energy-cap agent-ticks 13 vs
  1, deaths 640 vs 300, move-blocked-by-heavy-cell 879 vs 300); power: 72 scheduled faults, 5 not applicable
  (`move_into_heavy_cell`), 67 injected, 67 detected at the injected tick by all expected checks, all 9 kinds.
* **E6** (`worlds.jsonl`, 1,000 / 200 / 200 admitted worlds, no held-out or OOD world shares a `seed_used` with
  training): law forms: training vocabulary 14, held-out novel 0/200 (Wilson 95% [0, 0.019]), OOD novel 0/200
  ([0, 0.019]) -> E6.C2, C4, C5 fail, C1, C3 pass: **FAIL** follows. Secondary measures recomputed: rewrite class
  held-out 0/200 vs OOD 168/200; size motif 0/200 vs 161/200; WL topology 125/200 vs 200/200 (the latter confirms
  that WL topology cannot serve as a novelty test).
* **E10** (`equivalence.jsonl`, 110 rows): 0 first-mismatches for `jaxb.step` state and events, 0 for
  `jaxb.batch_step` (batches of 60/20/20/10), all `rollout` / `batch_rollout` finals equal; power controls flagged
  exactly at ticks 117, 375, 334, 189 (4/4).
* **E12** (`runs.jsonl`, 12 runs): 27 landed kills (14 external, 13 internal), every run >= 1 landed; final hash,
  history digest, learner sha, `log/` and `checkpoints/` tree digests equal the reference in 12/12; 0 missing
  blobs; full verified replay 1,500 ticks / 1,500 hashes in 12/12; every final invocation reports `resumed_from` >
  0 (the resume path was really used, not a silent restart), and 11/12 runs have abandoned tails set aside.

## (3) Re-execution from a fresh clone (random ~10% per E-id)

Units drawn with `random.SystemRandom` (picks recorded in `m1_acceptance_evidence/picks.json`); outputs compared
with the raw files after removing only wall-clock fields (`wall_s`, `generate_s`, `ref_wall_s`) and, for stores,
`manifest.json` timestamps/host/commit and `runner.jsonl`.

| E-id | units re-executed (random) | outcome |
|---|---|---|
| E2 | 6 of 55 worlds (default 2000001 [power], 2000016, 2000018, 2000029; dense 2100000 [power]; large 2300003), 12 runs, 18 injected faults | world rows, run rows (violations, coverage, final state hash, actions sha256) and power rows **identical** (6/6) |
| E10 | 6 of 55 worlds (default 3000000, 3000010, 3000023; dense 3100004, 3100005; ood_chem 3200008), 12 trajectories | trajectory and world `.npz` files **byte-identical** (12/12); phase B (step, batch_step, rollout, batch_rollout) identical rows; 3/3 power controls exact. Independently, my own loop (`e10_indep.py`, not N's harness) replayed the RAW actions from the RAW world files on `ref.step` and `jaxb.step`: every tick's digest equals the RAW record (12 x 1,000 ticks) |
| E6 | 140 of 1,400 worlds (100 train, 20 held-out, 20 OOD) | rows (law forms, classes, motifs, topology, firings) **identical** 140/140 |
| E12 | 2 of 12 runs (default 5000002; ood_chem 501578812), 5 kills | reference and final results equal the raw ones (tick, sha, history, learner sha); the reference store's and the interrupted store's `log/` and `checkpoints/` trees byte-identical to the RAW reference; same kill outcomes |
| E1 | 2 of 13 units drawn (dense 4100000, large 4300001) + the long run (added deliberately, N's flagged unit) | every per-unit check value identical; all store files (2,358 across live/cf/rep/forged and blobs) **byte-identical** except `manifest.json` creation time/host/commit (identical otherwise) and `runner.jsonl`; the only differing row field is `parent_digest.sha256`, which hashes the parent run directory including that timestamped manifest |

Every re-executed unit reproduced. The only differences were wall-clock fields, as expected.

## (4) Could the procedures pass without the property? Scope limits that must qualify a PASS

Ranked by how much they must qualify a PASS. None makes a verdict false at `b30608a42`; A1 decides what the
verdicts may be attached to.

**A1 (all PASSes) — the evidence is for `b30608a42` (contract v1), not for the integration head.** After
`b30608a42`, `feat/crucible-6-universe` merged contract v2 into `gen` + `ref` (`8d1655b8b`, 05:34:55: bonds, push,
excitation, marks, reference-only VM) and the run-store fixes C6-K-1..3 (`bd404ecde`). Spot checks with the head code (`ce346aadd`,
`head_drift.py`, `head_e12.py`) show that v1-config worlds are unchanged there: 3 E2 worlds (default, dense,
ood_chem) give identical world rows, identical final state hashes for both policies and 0 violations; 2 E10 worlds
give identical per-tick reference digests (jaxb is unchanged since `b30608a42`); one E12 run (dense 5100001) gives
`log/` and `checkpoints/` trees byte-identical to the raw reference and passes every comparison after its kills.
So the PASSes carry over to **v1-config worlds at the head** (on this sample), but v2 mechanisms (bonds, push,
excitation, marks, VM) are covered by none of these records, and the batched backend does not implement v2 at all.
The manifest must record E1/E2/E10/E12 as PASSED **at `b30608a42` / contract v1**, and each procedure must be rerun
(as `<ID>/v2` where criteria change) on v2 worlds at the commit that M2 is declared at.

**A2 (E1, E12) — the agents are dead for most of every default-config run, so "joint world + learner" resumption
is shown in few cases.** From the stores (`e1_verify.py`, `e12_alive.py`): in all 6 default E1 worlds the last
checkpoint with a living agent is tick 100 (of 2,000); in the 20,000-tick long run it is tick 0. Consequences:
* E1 long run: its counterfactual and replicate forks are at tick 0 (as N notes) and 99.3% of its 20,000 ticks (the last agent dies at tick 139)
  are agentless physics; its fresh-process continuation starts at tick 4,000 with no agent alive. "Persistence
  over a long horizon" is shown for world physics plus the learner's state bytes, not for an agent experiment.
* E1.C4 (fresh-process continuation): a living agent at the continuation checkpoint in only **4 of 13** units
  (dense 4100001, large 4300000 and 4300001, ood_chem 2672828452). Elsewhere the learner restore is still checked
  (its regenerated action stream and blob hash must match), but the world no longer depends on it.
* E1.C8 forgery ticks in default worlds are 56-167 although targets are uniform over 1-1,998: the fallback "last
  tick with a turnable agent" was used. The forgery is still a real one-action change while an agent lives and is
  caught exactly, so C8 is sound.
* **E12: 21 of 27 landed kills resumed from a checkpoint at which no agent was alive** (all 6 default runs die by
  checkpoint 200, ood_chem by 600, dense by 1,000). Of the 6 resumptions with living agents, 2 were at tick 0 (the
  kill hit the initial checkpoint), so only **4 mid-run resumptions of a world with living agents** exist (dense
  5100001 @300, dense 5100002 @400 and @700, ood_chem 3550474152 @500). E12.C3's learner-sha equality still
  checks learner restoration in every run.
* Fix for v2 of both procedures: longer-lived agents (energy, or the dense config's settings) in every config,
  and a criterion that a stated number of kills/continuations happen while >= 1 agent is alive.

**A3 (E12) — mid-write kills do land; no negative control.** Landed kills: 10 between a payload or blob write and
its commit record (6 `append:actions_written`, 1 `events_written`, 1 `hashes_written`, 2 `checkpoint:blobs_written`,
one of them at the tick-0 checkpoint), 3 right after a commit, 14 external at arbitrary points (log polling + 0-30
ms). 11/12 runs left abandoned tails that `resume()` set aside, and every final invocation reports `resumed_from` >
0, so the resume path (not a silent restart) produced the byte-identical logs. Missing: a power control showing
that a deliberately broken resume (dropped learner state, resume one chunk late) fails C2-C4; the comparisons are
sha-based, so I rate the risk low, but E12/v2 should add one. Not covered (N lists them): power loss, concurrent
writers, storage corruption, and **any resumption of the L1 PPO training loop** (`learn/train.py` has no
checkpoint/resume, review R-K-4): E12 is about kernel-recorded world experiments with a stand-in learner.

**A4 (E10) — this is not E10 as specified.** MASTER_SPEC E10 is "multiple world SCALES share validated semantics";
the procedure establishes reference-vs-batched-JAX equivalence on CPU at micro scale (<= 64x64, <= 16 agents). The
manifest must name it "E10 (M1 scope: backend equivalence)", leaving scale semantics open. Within that scope:
source padding is never exercised (every world has S = S_max: 6, or 24 for `large`), reaction padding is (R in
{2,4,6,8} batched with R_max 8; `dense` always R = R_max = 12), and the `R_max > 32` scan branch is not reached
(max R_max 12). Both gaps are covered outside the procedure by `tests/test_review_equivalence.py` (S and R
prefixes incl. 0 over 3,250 adversarial cases; R_max 40 scan path), which is not part of the evidence record.

**A5 (E2) — checker power verified beyond the preregistered controls; agent coverage concentrated.** The 9
preregistered faults exercise 9 of the 23 checks. I injected targeted faults for the other 14 (rock holding
matter, agent out of bounds, tick skip, terrain change, dead agent turning / holding energy, inconsistent death
event, energy above cap, wrong rotation, spurious signal, wrong last_ok, wrong denergy, negative event, moving
ledger_atoms_out) into a real transition: **each fires its check** (`e2_power_extra.py`), so no check is
vacuous. Coverage caveats: agent checks run over 234,157 alive agent-ticks (agents die early in most runs); 55,777
of the 55,842 successful REACTs come from the privileged `chemist` controller; the rare-event minima are low
(energy-cap agent-ticks >= 1, met 13 times; same-tick MOVE conflicts >= 3, met 47). E2 checks the reference
backend only (the batched backend through E10). The energy balance uses `ref.invariants.total_energy` (CD's
module, a pure function of state that is the contract formula verbatim). None of this weakens the PASS.

**A6 (E6) — the FAIL is the correct, preregistered result.** The atom-level rewrite class would separate the
sets (OOD 168/200 vs held-out 0/200) but, as PROCEDURES.md argues, only along the molecule-size axis of the same
14 law forms, invisible to agents except through which species transform into which. The gating choice was fixed
before the evidence run (the change from rewrite class to law form came from review R-E6-1 after the pilot and is
documented), so there is no post-hoc criterion change. The FAIL reflects contract v1's fixed rule schema; E6/v2 on
contract-v2 worlds is the right next step, with the same in-distribution baseline.

**A7 (process) — sound.** Registration preceded the first evidence run by 4 minutes; one evidence directory per
E-id; records equal raw `result.json`; clean tree; pilots on disjoint seeds at an earlier commit, their changes
documented in PROCEDURES.md.

## What I could not check
* Whether other, unrecorded evidence runs were made and discarded (only the raw root was inspected; none visible).
* Machine/power-loss durability (fsync ordering is exercised by E12, a real power cut is not), GPU behaviour.
* Runs longer than 20,000 ticks; populations beyond 16 agents.
