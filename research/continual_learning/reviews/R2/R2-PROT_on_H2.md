# R2-PROT on H2 (Protected Slot Memory) — protected computation, dependency closure, integrity

Reviewer: R2-PROT (session 2; authored no proposal). Lens: protected computation and its full dependency closure,
integrity under adversarial or incidental state change, optimiser/normalisation/EMA leaks, finite precision and
environment assumptions. Target: `proposals/H2/PROPOSAL.md` and `proposals/H2/proto/slotmem.py` at commit
`cdae4502c` (unchanged at `024c1cfd3`). All checks ran on CPU 49, 1 thread, numpy 2.5.4, Xeon Gold 6330 (AVX-512);
scripts and raw outputs are in `reviews/R2/checks/R2-PROT_on_H2_*` (`.py` + `.json`/`.out`).

## 0. Verdict

Theorem 1 is **correct as a statement about the operator set U1–U3**: no authorized learning operation changes a
protected output bit. I tried to break it with authorized operations only (contradictory, 1e300, NaN and inf targets on
protected inputs and their near-duplicates; consolidations; arbitrary batch composition, order, NaN rows, singletons,
thread count) and failed: 0 of 1,495 protected probes changed [EMP-ours, `_integrity.json`, `_env.json`].

The **implementation does not enforce the operating conditions the theorem rests on**, and several closure elements are
outside every check PSM has. Mutating them changes protected outputs while the load succeeds and `locked_digest()` is
unchanged (silent drift):

| closure element (DIRECTIVE §17) | probes changed / 1,495 | PSM notices? |
|---|---|---|
| unlocked value of a **sealed** bank read by probes protected in later banks (+1.0) | 10 | no (digest hashes only `V[locked]`) |
| gate rule `sig`→`mask` (config, in process or edited in the state file) | 54 | no |
| gate rule `sig`→`sigwm` (with or without written-bitmap change) | 934 / 541 | no |
| footprint-signature constants `_SIG_C` (dependency version: generated at import from numpy's `Generator`) | 1,193 | no |
| numpy SIMD dispatch AVX-512 → AVX2 (cross-host, softmax weights) | 51 / 797 | no; `clr.verify` does flag it |
| float32 copy of the newest bank's values in the file | 299 | only if a digest is compared out of band |
| reversed signature array in the file | 417 | only if a digest is compared out of band |
| `load(..., gate='mask')` under `python -O` (the cfg check is an `assert`) | 54 | no |

Elements that **do** fail closed or are detected: query map, sub-keys, softmax temperature, input normaliser and
address-map seed (content hash, load refused); a 1-ulp locked value and a removed lock (digest).

The headline count **"0 failures in 895,063 re-evaluations" is a regression test, not a reliability estimate**. It counts
≤ 419,697 distinct probe inputs, about 2.1 evaluations each, in 72 runs on one host, one numpy build and one dispatch
target. None of the operating conditions (OC1–OC5) was varied, and only a violation of an OC can produce a failure
under Theorem 1. H2 §10 says this itself; the directive §5.4, STATUS and the commit title quote the number without the
qualification.

**Verdict.** PSM is a sound *design* for a bitwise-protected exception store. As implemented, its integrity guarantee is
incomplete: the digest, the load check and the declared OCs all under-cover the dependency closure. All of these are
fixable at low cost (§5). None of the fixes touches the main scientific limitation, which is outside my lens and which H2
reports honestly: protection covers registered footprints, not task distributions.

## 1. Central claims and guarantees restated (exact assumptions)

- **Theorem 1 [THM-ours, H2].** For a probe p protected at epoch v in bank j: `bits(R(p; Θ_t)) = bits(R(p; Θ_v))` for
  all t ≥ v and every sequence of U1 (masked ridge writes to the newest bank), U2 (verify, lock, add signature) and U3
  (seal, append bank). Assumptions:
  - OC1: same read code; address-map content hash equal.
  - OC2: IEEE binary64 round-to-nearest and the same ufunc implementations (`exp`).
  - OC3: state loaded intact (`locked_digest`).
  - OC4: only U1–U3 mutate state.
  - OC5: no memory corruption.
- **Corollary 1.** Per-query certificate: an input is frozen if its gate closes before the newest bank, or if its
  newest-bank footprint is fully locked.
- **Prop. 2 / 3 and the capacity corollary.** Learnable iff an unlocked slot with nonzero weight exists. Durable facts
  per bank ≈ (H_m/m)·N under the assumption (A1), which H2 itself says is false (so the formula is an approximation).
  Durable bitwise-protected capacity ≤ N per bank plus facts that are already correct.
- **Empirical claim [EMP-ours, H2].** 0 bit failures over 895,063 probe re-evaluations, and a 3.35e-6 upper bound on the
  per-evaluation failure rate. Per E4, the result survives save → fresh process → continue → third process.

What is **not** claimed by H2, correctly: retention of unregistered inputs, cross-CPU or cross-library identity,
bitwise identity in `nullspace` mode, correctness of what is frozen.

## 2. Strongest objections

**O1. The integrity digest does not cover the read closure** [CODE `slotmem.py:575-586`; EMP-ours `_integrity.json` A2b, A4,
A6, A8c].
- `locked_digest()` hashes, per bank: the address-map hash, the lock bitmap, `V[locked]`, the signatures and the sealed
  flag.
- But Theorem 1's own proof (step 2) shows that a probe protected in bank j reads `V_b[F_b(p)]` of every earlier bank
  b < j. That footprint generally contains **unlocked** slots: p's gate was open there because p was *not* protected
  there. Those values are constant only by OC4 (nobody writes sealed banks), and the digest cannot see a change to them.
- Measured: +1.0 on one unlocked slot of sealed bank 0 changed 10 protected probes by up to 0.84 with the digest
  unchanged. A +1-ulp change on the same slot was rounded away, so 0 probes changed.
- The digest also omits:
  - the gate type and `wm_theta` (config);
  - the `written` bitmap (read by the `sigwm` gate);
  - the signature function's constants `_SIG_C`, which are generated at import by
    `np.random.default_rng(12345).integers` (`slotmem.py:174`) and are neither stored nor hashed.

  NumPy's `Generator` streams are not promised to be stable across versions [HYP; NEP 19 not fetched this round]. A
  change of `_SIG_C` makes every stored signature miss: 1,193 of 1,495 probes changed (max 3.6). Probes protected in
  sealed banks start reading later banks.
- H2 §10 says the digest "detects" OC3/OC5 corruption and turns it into an availability problem. That holds for locked
  values only, not for the closure.

**O2. Environment (OC2) is declared but neither recorded nor checked: no fail-closed path** [EMP-ours `_env.json`].
- The softmax weights use `np.exp`, which numpy dispatches per CPU feature level. RET-G had already measured 4.6% of
  `np.exp` values differing by 1 ulp without AVX-512 [EMP-ours RET-G DETERMINISM.md].
- A softmax PSM state loaded in a fresh process with `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"` (what an
  AVX2-only host runs):
  - 51 of 797 protected probes (6.4%) changed bits (≤ 4.4e-16 abs, ≤ 64 ulp);
  - 176 of 2,000 unregistered queries changed bits;
  - the load succeeded and the digest was equal.
- The lab's existing checker (`clr.verify.RetentionVerifier.verify_fresh_process`) on the same state reported
  **FAIL**, naming `numpy_dispatch: X86_V3,X86_V4,AVX512_ICL -> X86_V3`.
- With `weights="uniform"`: 0/797 changed, and the checker correctly downgraded to `RETAINED_ON_PROBES_ONLY`.
- Thread count 1→2: 0 changes for both weightings (the read path has no BLAS) — supports H2.
- So the guarantee holds per host class. Moving the artefact across hosts silently breaks it. PSM should bind its state
  to an environment fingerprint and refuse, or downgrade, on mismatch (DIRECTIVE §17).

**O3. Serialisation is not a checksummed manifest; configuration and code are outside the verified closure**
[CODE `slotmem.py:521-606`; EMP-ours F1–F5b].
- `state_dict()` stores no digest. `load_state_dict()` checks only address-map hashes, plus `cfg` equality through an
  `assert`.
- Consequences, each measured:
  - A state file whose cfg says `gate: mask` loads silently and changes 54 probes. The saved cfg is compared with
    itself, so the check passes.
  - Values saved as float32 are silently cast back: 299 probes changed.
  - A reversed signature array breaks `searchsorted` silently: 417 probes changed.
  - `load(path, gate='mask')` is refused (`AssertionError`), but under `python -O` the assertion is gone and the
    learner serves with 54 probes changed.
- OC1 ("same read-program code") is not verified at all: no code hash. `clr.verify` hashes source files; PSM does not.
- In each of these cases the PSM design could fail closed and the implementation does not.

**O4. "0/895,063" is not 895,063 independent trials** (DIRECTIVE §11 H) [EMP-ours `_count.out`].
- Split per experiment:

  | experiment | evaluations | distinct probes (upper bound) |
  |---|---|---|
  | E1 | 417,271 | ≤ 298,610 |
  | E6 | 278,714 | ≤ 28,655 |
  | E2 | 60,987 | 60,987 |
  | E4 | 60,094 | ≤ 14,342 |
  | E3 | 47,270 | ≤ 8,540 |
  | E5-A | 30,727 | ≤ 8,563 |
- Total: 895,063 evaluations of ≤ 419,697 distinct synthetic probe inputs, 72 runs, 1 environment.
- Re-evaluating a deterministic program is perfectly correlated. Even counting only distinct probes, the rule-of-three
  bound would be 7.1e-6 per probe, not per evaluation, and only for *this* implementation and environment.
- By Theorem 1 the only failure causes are OC violations, and none was sampled. The count is therefore uninformative
  about the residual risk, which O1–O3 show is concentrated in under-declared closure elements.
- H2 §10 is honest about this. The number should not travel without the qualification.

**O5. Write masks protect values; nothing protects the *inputs* to the memory.**
- The closure starts at the bits of x. In any CAM integration x comes from an encoder (or trunk) that is outside PSM.
- E5-D margins: P(top-k margin < 1e-6) = 8e-5 per head. A 1-ulp upstream change, for example a BLAS thread change in
  the encoder (RET-G), therefore keeps most footprints. But softmax weights change, so outputs change at ~1e-16, and a
  footprint flip opens or closes a gate, giving an O(1) change.
- With uniform weights, an upstream perturbation that preserves every footprint gives bit-identical outputs (the
  certificate region is the intersection of top-k cells). Nobody measured how large that region is for real encoder
  drift [HYP].
- H2 §15 states the hybrid problem. The review point is that "exact retention" for CAM requires the encoder to be in
  the same closure, under the same bitwise discipline.

**O6. Growth makes the closure, the active compute and the integrity surface grow with protected count.**
- `_forward` computes the address and value read of **every** bank for every query, whatever the gate
  [CODE `slotmem.py:322-330`]. Active cost is linear in the number of banks.
- A probe protected in bank j depends on the unlocked contents of all j earlier sealed banks, so the per-probe closure
  grows with the bank index.
- `max_banks = 8` is a silent plasticity cap: E4 runs ended at 8 banks.

**O7. Protection freezes the training target, not the truth.**
- `verified` means "fit to the training target within tol": noisy targets are frozen exactly.
- My fuzz confirms that contradictory later evidence on a protected input is silently ignored (0 bits changed).
- That is correct under Theorem 1, but there is no revision path: versioned migration is not built (H2 §4.4). Under
  DIRECTIVE §11 F this is "knowledge revision blocked", not retention.

## 3. Counterexamples and executable checks

| check | what it tests | result | supports / refutes |
|---|---|---|---|
| `R2-PROT_on_H2_integrity.py` A1 | +1 ulp on a locked value | 0 probes changed, digest changed | supports H2 (replicates E4) |
| … A2b | +1.0 on an unlocked slot of a sealed bank read by later-bank probes | 10 changed (max 0.84), digest unchanged | **refutes "digest covers the closure"** |
| … A3, A5, A7 | query W +1e-12; τ·(1+1e-15); input scale 1+1e-15 | 1,289 / 1,047 / 1,019 changed; digest changed | supports (content hash) |
| … A4, A4b, A8c | gate rule changed in process | 54 / 934 / 541 changed, digest unchanged | **refutes (config not in closure)** |
| … A6 | signature constants `_SIG_C` changed | 1,193 changed, digest unchanged | **refutes (dependency version)** |
| … F1, F2 | state-file tamper: reversed sigs; float32 values | 417 / 299 changed, load OK, no stored digest | **refutes fail-closed load** |
| … F4, F5, F5b | edited cfg in file; load override; override under `python -O` | 54 changed silently / refused / 54 changed silently | **refutes fail-closed load** |
| … support | batch permutation, chunks of 13, singletons, NaN/1e300/random rows in the batch | 0 changed | supports Thm 1 (row-locality) |
| … fuzz | 40 adversarial authorized U1–U3 rounds (contradictory, 1e300, NaN, inf targets; consolidations) | 0 changed; newest bank holds non-finite values | **supports Thm 1** |
| `R2-PROT_on_H2_env.py` | fresh process under AVX2 dispatch / 2 threads; softmax vs uniform | softmax 51/797 changed, silent; uniform 0; threads 0; `clr.verify` FAIL with cause named | refutes the cross-host scope; supports thread invariance |
| `R2-PROT_on_H2_count.py` | composition of the 895,063 | ≤ 419,697 distinct probes, 72 runs, 1 environment | qualifies §11 H |

Mathematical counterexample (no code needed):
- Theorem 1 step 2 relies on sealed banks being constant. That constancy is a property of OC4 (the operator set), not of
  OC3 (the digest).
- So "OC3 verified by `locked_digest`" does not imply that the inputs to step 2 are intact.
- The closure of p contains `∪_{b<j} V_b[F_b(p)]`, and that set is not contained in `∪_b V_b[L_b]`.

## 4. Most decisive experiment (pre-registrable)

**Closure-completeness red team plus old-task generalisation, against simple baselines at matched bytes.**

Learners:
- (i) PSM-bitwise as is;
- (ii) PSM with the §5 fixes;
- (iii) analytic random-feature ridge with a *materialised* readout W per frozen module, guarded by `clr.verify`;
- (iv) MLP + reservoir replay, guarded by `clr.verify` on registered probes.

Stream: E-B-style task-agnostic stream, ≥ 1,000 task shifts.

Protocol:
1. At 10 checkpoints, apply n = 300 random single-element mutations per closure class. Classes: protected value,
   unlocked sealed value, query map, normaliser, gate or threshold config, signature or hash constants, code file,
   numpy dispatch, thread count, batch protocol, serialised field, dtype.
2. Record whether the system (a) serves with changed protected bits (**silent drift**), (b) refuses or downgrades
   before serving (**fail-closed**), or (c) is unaffected.

Pre-registered success:
- (1) zero silent-drift events in every class: 95% upper bound < 1% per class at n = 300;
- (2) zero false refusals for mutations outside the declared closure;
- (3) worst-task forgetting on held-out instances (§11 C) ≤ that of (iii) + 0.05.

Predictions:
- (i) fails (1).
- (ii) passes (1)–(2) and fails (3), as E3 already suggests.
- (iii) passes (1) only if W is materialised (RET-G) and fails (3) only under capacity contention.
- (iv) fails (1) on probes but may pass (3).

This separates "integrity of what is frozen" from "retention of what was learned", the two axes the directive (§11 A
vs C) requires.

## 5. What is genuinely complementary (what I would adopt)

- **Row-local, BLAS-free, FMA-free read kernels.** Batch- and thread-invariance held in every check. With uniform
  weights the read path contains only correctly rounded IEEE operations, which also survived the AVX-512 → AVX2
  dispatch change. This is the cleanest known way to make a protected read *host-class independent*.
- **Exact-zero gating with `np.where` and frozen-state gates.** NaN and inf in unprotected state cannot leak into
  protected rows. Verified under adversarial writes.
- **State audit over probe audit (C-H2-9).** Confirmed: probe checks missed the 1-ulp tamper. Extended here: the
  digest must hash the *closure*, not the locks.
- **The per-query certificate (Corollary 1)** as a runtime downgrade signal.
- **Fixes, cheap and concrete:**
  - hash `V` of sealed banks entirely;
  - hash the cfg, `_SIG_C` (or store it in the state), the read-path source and `numerical_env()["numpy_dispatch"]`;
  - store the digest in the state file and verify it on load;
  - replace `assert` by `raise`;
  - refuse float dtype changes on load;
  - sort or verify `sigs` on load;
  - use `clr.verify.save_state`/`load_state` (three checksum layers) instead of bare `np.savez`.
- **Gap in the lab's own checker.** `clr.verify` hashes whole state-dict leaves. PSM's closure is row-level and grows
  append-only (new locks while old locked rows must stay fixed), which leaf hashing cannot express without flagging
  every write (Q-R2PROT-1).

## 6. The 17 questions of DIRECTIVE Part 5 §10

1. **What exactly is preserved?** The output bits of the PSM read function at each registered probe input (and at any
   input that currently passes the Corollary-1 certificate). Conditions: OC1–OC5, the same host class and the same code.
   Nothing about nearby inputs or task performance [THM-ours H2; EMP-ours here].
2. **What may change?** Unlocked values of the newest bank, new banks and their address maps. Everything else is frozen
   by operator design. Changes outside the operator set are detected only for address maps and locked state (O1, O3).
3. **Mathematical guarantees.** Theorem 1 (bitwise, conditional), Corollary 1, Prop. 2 (learnability) and the capacity
   bound D ≤ N per bank plus already-correct facts [THM-ours H2]. Prop. 3 is an approximation under the false
   assumption (A1).
4. **Numerical approximations.** The nullspace mode (tolerance 1e-14 to 1e-10), the Prop. 3 numbers, and cross-host
   identity with softmax weights (fails: 6.4% of probes) [EMP-ours].
5. **Privileged routing?** No task id at test. The `sig` gate is an exact-match lookup of footprint signatures (an
   episodic index), computed from frozen state. The region gate (`sigwm`) killed plasticity (H2 P12).
6. **Unseen examples?** No guarantee. Certified test fraction 0 and old-task test scores decay (H2 E3) [EMP-src H2].
7. **Contradictory evidence?** Ignored for protected inputs: 0 bits changed under contradictory and non-finite targets
   (fuzz). There is no revision path, because versioned migration is not built (O7).
8. **Mechanism changes and returns?** No mechanism notion. Old-regime outputs are kept only at exact probe inputs. A
   new regime that reuses protected footprints is blocked. Recurrence is "handled" only when inputs repeat bitwise.
9. **Saturation?** A write is blocked exactly when the footprint is fully locked (H2 Prop. 2, confirmed by H2). Growth by
   banks continues up to `max_banks` (8 by default), after which plasticity ends silently (O6).
10. **Noisy observations?** Verified-against-target protection freezes noise exactly (O7). Novelty gating limits
    metadata growth on recurring inputs (H2 E6).
11. **1,000 / 10,000 task shifts?** 1,000 tested (E1, random facts). Banks and active compute grow linearly with
    protected count. The per-probe closure grows with its bank index (O6). 10,000 shifts not tested.
12. **Shared representations must change?** Impossible in place. Only new frozen banks with new address maps are
    allowed, so a hybrid with an evolving encoder is not bitwise (O5, H2 §15).
13. **Persistent memory complexity?** Per bank N·out·8 bytes plus bitmaps plus 8 bytes per signature. Linear in the
    number of protected items (H2 Corollary). About 10× a hash map per fact (H2 §6).
14. **Active computation?** O(#banks · (query map + 2·n·d_k/2 + k·H·out)) per query. Every bank is evaluated whatever
    the gate (O6).
15. **Beats simple replay?** For exact memorisation at matched bytes, yes (H2 E1: 0.99 vs 0.14). On generalisation
    streams, no (H2 E3: comp 0.21 vs MLP 0.82) [EMP-src H2].
16. **Novel combinations?** No: held-out comp 0.09 vs analytic 0.81 [EMP-src H2].
17. **Truly learns neural parameters?** It writes a parametric value table by ridge corrections. Retention rests on
    exact-match gates and frozen random addressing, which is functionally an episodic index with interpolation. H2 §15
    concedes the "parametric" status is debatable.

## 7. Proposed KB entries

Claims:

- [C-R2PROT-1] PSM's `locked_digest()` does not cover the dependency closure of protected reads. Each of these
  mutations changed protected outputs with the digest unchanged (out of 1,495 probes):
  - unlocked values of sealed banks (read by probes protected in later banks): 10 changed;
  - gate type (`sig`→`mask`): 54; (`sig`→`sigwm`): 934;
  - signature-hash constants `_SIG_C` (generated at import from numpy's Generator, not stored): 1,193;
  - `sigwm` gate with written bitmaps cleared: 541.

  — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_integrity.json
- [C-R2PROT-2] A softmax-weighted PSM state loaded in a fresh process under numpy AVX2 dispatch
  (`NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`) changed 51/797 protected probe outputs (≤ 64 ulp,
  4.4e-16 abs). The load succeeded and the digest was unchanged. Uniform weights: 0/797. Thread count 1→2: 0/797.
  `clr.verify` fresh-process verification reported FAIL and named `numpy_dispatch` — [EMP-ours]
  reviews/R2/checks/R2-PROT_on_H2_env.json
- [C-R2PROT-3] The H2 total of 895,063 bitwise probe re-evaluations comprises ≤ 419,697 distinct synthetic probe inputs
  (≈ 2.1 evaluations each) in 72 runs, on one host, one numpy build and one SIMD dispatch target. No operating condition
  was varied, so it is a regression test of the implementation, not a per-query reliability estimate (DIRECTIVE §11 H)
  — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_count.out
- [C-R2PROT-4] PSM Theorem 1 survived adversarial *authorized* operation sequences and arbitrary batch composition:
  - authorized operations: contradictory, 1e300, NaN and inf targets on protected inputs; 40 consolidation rounds;
  - batch composition: permuted order, chunks, singletons, NaN, huge and random rows in the batch;
  - thread count 1 vs 2.

  Result: 0 protected bits changed — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_integrity.json, _env.json
- [C-R2PROT-5] PSM state files carry no checksum, and cfg and read-path code are unverified. Each of these loads
  without error:
  - an edited cfg (`gate: mask`): 54/1,495 probes changed;
  - float32-cast values: 299/1,495;
  - a reversed signature array: 417/1,495;
  - a load override under `python -O`, because the config check is an `assert`: 54/1,495.

  — [EMP-ours] reviews/R2/checks/R2-PROT_on_H2_integrity.json

Open questions:

- [Q-R2PROT-1] How to verify an append-only protected closure incrementally? The requirement: old locked rows and
  sealed banks unchanged while new locks are added. `clr.verify` hashes whole state-dict leaves and would flag every
  newest-bank write. A Merkle or prefix hash over (bank, slot, lock epoch) is a candidate.
- [Q-R2PROT-2] Cross-host bitwise identity of softmax read weights: a correctly rounded `exp`, fixed-point weights, or
  per-host-class scoping with an environment fingerprint and refuse/downgrade on mismatch?

Disagreements:

- [D-R2PROT-1] H2 §10: "silent memory or disk corruption is *detected* by the locked-state digest" vs R2-PROT: the
  digest covers locked rows, address maps, signatures and sealed flags. It does not cover the unlocked sealed-bank
  values, the gate config or the signature function that protected reads depend on. Detection holds only for the
  hashed subset — status: open; fix proposed in §5.
