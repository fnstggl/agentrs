# Independent review: Phase 3 BUILD (WS-P3B, `c6/p3b-1` fe86d5bcc), focused on the O2 verification path

Reviewer: WS-REV (independent; did not write the build, the verifier or the draft).
Date: 2026-12-09. Engineering review; DEVELOPMENT data only.

**Material.**
* Code and documents: `docs/PHASE3_BUILD.md`, `learners/{remote_protocol,remote_host,arm_factory}.py`,
  `discovery/{o2,start_moved}.py`, `experiments/discovery/phase3/*` (driver, protocol, contrast, guards, p3_seal,
  o2_equivalence, smoke).
* Tests: `tests/test_o2_learner_process.py` and `tests/test_phase3_build.py`.
* Smoke runs (read only): `/workspace/crucible6-runs/p3b/`.
* Governing: PHASE3_PREREG_DRAFT revision 2; D6-106 (O1 / O2) to D6-108.

**What I did not touch.** I never opened, created or listed the sealed root. Every sealing test used a stand-in
directory under `/workspace/crucible6-runs/rev/`, with `protocol.SEALED_ROOT` replaced by a stand-in before any guard
call.

**Reviewer evidence and compute.** Evidence is in `docs/reviews/rev_phase3_build_evidence/`: scripts, JSON outputs
and logs. Compute was about 0.9 CPU-h on 30-31,86-87, with taskset outside every wrapper.

## Overall verdict

* **O2 holds for the property the ruling asks: no content path.** I found no path by which mechanism records,
  world parameters, evaluator files, evaluator memory or environment, or the sealed salts can reach learner code at
  verification time.
* **Bit-equivalence reproduces at the head**, including one new object-path configuration (CAM on A2-ignition).
  The committed evidence, however, was produced with the O2 code as it stood before two later commits; regenerate it at
  the registration commit.
* **The lead's provisional position.** I agree that Landlock is adequate for O2 against a fixed, audited learner,
  with three corrections to what the build doc says the restriction does.
* **The O1 guards fail open in four places.** Each one is cheap to fix.
* **Ready for registration after the required fixes below**, and after the already-ruled redesign and
  re-validation of the contrast inference (D6-108).

## Verdict per item

| # | item | verdict | evidence |
|---|---|---|---|
| 1 | Is there a data path into learner code at verification time? | CONFIRMED: no content path. PROBLEM: three channels are mis-stated | Real `LearnerProcess`: only stdin (/dev/null), stdout / stderr (its own log) and the two pipes; an inheritable evaluator fd was not inherited; the environment is the whitelist only (a salt variable and a "MECH_TYPE" variable were dropped). Under `restrict()` (ABI 4): opens of a stand-in sealed salt, run-tree records, repository files outside `src`, `/proc/<evaluator>/{cmdline,environ,mem,fd}`, `/proc`, `/tmp` and `/dev/shm` are denied; TCP is denied. **Not denied:** `stat()` of guessed paths (size and mtime returned, as disclosed); **connect to pathname and abstract UNIX sockets, and UDP send** (not disclosed: the doc says only "no TCP bind or connect"); `kill()` of the evaluator. |
| 2 | Lead's position (Landlock adequate against a fixed, audited learner) | CONFIRMED, with conditions | No channel carries evaluator content. The open channels (UNIX / UDP sockets, signals, stat metadata) are usable only by learner code written to probe. The vendored CAM core (1,951 lines) has no socket, stat, listdir, glob, walk or subprocess call; its adapter reads only `/proc/self/maps`. The full jail would add a separate uid, a private filesystem view and seccomp (see below). |
| 3 | Re-run of the bit-equivalence evidence | CONFIRMED at the head; PROBLEM: the committed evidence is stale | Two committed configurations re-run with WS-P3B's own script: ppo-1e6-intake (48 rollouts, 0 mismatches, results identical) and frozen-init-catalysis (48, 0, identical). One new object-path configuration, CAM-baseline 6.0 at 1e5 on A2-ignition with 4 worlds: 31 rollouts, 0 mismatches, results identical, vanish INCONCLUSIVE path included. **Evidence staleness:** all 6 committed configurations were produced with an earlier O2 code (protocol schema b07bba4a at 921505060). The O2 code changed afterwards (f3a75aeba, febf6ca60; head schema c0e98afd). My 3 re-runs are at head. |
| 4 | Do the O1 guards fail closed? | PROBLEM: four fail-open paths | (a) A registered training run given another `--sealed-root` is not refused after the real eval receipt exists. (b) A smoke run reaches the real root through a symlink (`is_real_root` compares strings). (c) The mint's live-training scan misses `--role=primary`; the manifest's "every run completed" check is the backstop. (d) `--require-pushed` is optional, so git order (D6-89 F2) is not enforced by default. Also: the mint creates its `sets/` directory only after world selection, so the "mint has started" refusal has a window. |
| 5 | Initial-weights keying and the frozen-control ledger | CONFIRMED | `init_tag` does not depend on the checkpoint. The table ledger key is (tag, block set id, seeds, E, v3 sha prefix), and a recomputation that differs raises. The regenerated initial checkpoint is checked against the sha256 recorded at run start. Gap: the scorer checks kept checkpoints against the run state, not against the committed manifest the mint verified. |
| 6 | The training entry point's imports | CONFIRMED | In a fresh interpreter, a smoke training run (ppo, seed 950, budget 1,000) completed and imported no `crucible6.discovery`, `evalx`, `gen` or `iso` module and not `p3_seal` or `contrast` (`MODS []`). |
| 7 | Build list: missing or mis-built | PROBLEM (classification needed) | Must exist **before registration**, because they are part of the registered code tree (a later change is a deviation under draft 6.4): the discovery-registry records written by the scorer; the decision on descriptive D1 / D2 (build it or cut it); the redesigned contrast inference (D6-108). **Before running**, as a fixed formula in the draft if not as code: the compute-normalised view's computation. **Before the results review only:** the report renderer, if it computes nothing beyond the contrast JSON. |

## Evidence

### 1. Data paths into learner code at verification time

**Topology and protocol** (read in full):
* `remote_protocol` frames are checked by the sender and the receiver.
* To the learner, the arrays are the LEARNER_BATCH_KEYS fields plus `key`. The arguments are scalars and two JSON
  objects at `init`.
* Blobs carry checkpoint bytes only.
* The learner process is `python -I -B remote_host.py` (no fork). Landlock is applied before any third-party
  import. The only startup hook in the venv is `distutils-precedence.pth`, which starts no thread.

What I checked, path by path:

| candidate path | finding |
|---|---|
| inherited fds | `Popen(..., pass_fds=(r1, w2), close_fds=True)`. I measured it on a real `LearnerProcess`: fds 0 → /dev/null, 1 and 2 → `<home>/host.log`, 4 and 7 → pipes. An evaluator fd made inheritable before the spawn was **not** inherited. |
| environment | The whitelist only: CUDA_VISIBLE_DEVICES, HOME, JAX_PLATFORMS, LANG, MKL_DYNAMIC, OMP_NUM_THREADS, PATH, PYTHONDONTWRITEBYTECODE, TF_CPP_MIN_LOG_LEVEL. `P3_EVAL_SALT` and `MECH_TYPE`, set in the evaluator, were absent. |
| shared temporary files | The home is a fresh `mkdtemp`, 0700. The evaluator puts only `host.log` (the child's own stdout) there and removes the directory at close. `/tmp` and `/dev/shm` are denied to the learner. |
| checkpoint bytes | The learner's own bytes, sha256-checked against the run state (and, for the initial checkpoint, regenerated inside the learner process). They are produced by training, which never sees sealed worlds (minted after training). |
| `init` objects | `config_json` is the block's `cfg.to_json()`. **I verified that the A2-mixed, A2-intake, A2-thermal, A2-ignition, A2-mixing and A2-catalysis configurations serialise identically**, so it carries no type. `arm_spec` passes `check_spec` (declared keys only). |
| `key` (fused subkey) | An opaque threefry output; the label holding the set id never crosses. The same subkeys reach the policy on the in-process (calibrated) path. Repeated subkey sequences (CRN of `<arm>@init`, paired intervention runs) can be recognised only by learner code that keeps state across calls, and fused cores are pure jitted policy steps. No new information. |
| `observe(replaced, action)` | Tells an object-path learner that its action was replaced (the ablation is active). The in-process engine hands the same executed action to `observe`, so this is the v5 interface, not an O2 leak. It is an evaluator-condition signal, unusable by a fixed learner. |
| files outside the read set | Probe (`o2_probe_child.py`, the build's own `restrict()`), ABI 4. Denied (EACCES): a 0600 stand-in salt; a run-tree record (`/workspace/crucible6-runs/p3b/smoke/run1/pools/manifest.json`); `docs/` outside `src`; `/proc/<evaluator>/cmdline`, `environ`, `mem`, `fd/0`; listing `/proc`; `/proc/1/cmdline`; listing `/tmp`; `/dev/shm`; a write outside home. |
| metadata of guessed paths | `stat()` returns the stand-in salt's size and mtime, and `exists()` answers. Disclosed (deviation 1). It cannot read content. It *can* reveal which type is being scored if the evaluator writes type-named files at known paths (the scorer writes `.../d3/<arm>-<role>/<type>/`). |
| sockets | **TCP connect: denied.** **UNIX sockets: allowed.** The probe connected both to a pathname socket outside its home and to an abstract socket, and both listeners accepted. **UDP send: allowed.** Landlock ABI 4 mediates only TCP bind / connect. The build doc states only "no TCP bind or connect", so this is undisclosed. No evaluator component serves data on a socket, so this is a channel, not a data path. But it reaches every local UNIX-socket service (e.g. supervisord's control socket) and the network over UDP. |
| signals | `kill(evaluator, 0)` succeeds: the learner can signal (kill) the evaluator or other processes. That is a denial of service, not a leak. |

**What the full E11 jail would add over Landlock.**
* A separate uid: DAC protection of the 0600 / 0700 evaluator files, in case a path rule is ever misconfigured.
* A private filesystem view (chroot / mount namespace): no metadata of evaluator paths at all.
* seccomp: no `socket()` (closing UNIX and UDP), no `kill()` / `ptrace()` outside the process.

None of these closes a content path that is open today. Two cheap measures cover the substantive part:
* a seccomp filter (or, from kernel 6.12, Landlock ABI 6 scoping) denying `socket(AF_UNIX / AF_INET / AF_INET6 /
  AF_NETLINK)` and `kill` outside the process, after the learner's imports;
* scorer output names that do not encode the type during a unit (or creating them only after the unit).

### 2. The lead's provisional position

I agree: Landlock is adequate for O2 against a fixed, audited learner. Every path to evaluator content is closed,
and the residual channels need learner code that probes the filesystem or opens sockets. A quick audit found no such
code:
* the vendored CAM core: 1,951 lines with no socket, stat, listdir, glob, walk or subprocess call; the adapter reads
  only `/proc/self/maps`;
* the fused arms: jitted pure policy steps.

Conditions:
1. Correct deviation 1 in PHASE3_BUILD.md and in the registry's `sealing.isolation` text: UNIX-domain sockets, UDP
   and signals are not restricted.
2. Either add the socket / signal filter above, or have the lead accept these channels explicitly with the audit
   statement.
3. Assert in `LearnerProcess` (or the driver) that `config_json` equals the training pool manifest's `cfg_json`. Today
   it is type-free only because the A2 configurations happen to be identical.

The training-time process is a different matter. It runs learner code as root, with no Landlock, beside the training
pool's mechanism records in `<runs_root>/evaluator/` (the draft accepts procedural isolation there). The same
`restrict()` could be applied to training at almost no cost; it is a nice-to-have.

### 3. Bit-equivalence re-run

Setup:
* script: `experiments/discovery/phase3/o2_equivalence.py`, imported unchanged, with one configuration added
  (`o2eq_rerun.py`);
* checkpoints: Phase 2 development checkpoints, read only;
* worlds: the A2 development block 90000+;
* rule: DISC_D3 v3, full verification (every check).

| configuration | rollouts | identical result | rollout mismatches | verdict | note |
|---|---|---|---|---|---|
| ppo-1e6-intake (committed) | 48 | yes | 0 | REJECTED | Checks equal the committed evidence's: reproducibility, generalisation, attribution FAIL; intervention and utility PASS |
| frozen-init-catalysis (committed) | 48 | yes | 0 | REJECTED | Checks equal the committed evidence's (intervention INCONCLUSIVE) |
| CAM-baseline 6.0 at 1e5, **A2-ignition** (new), 4 worlds x E 4, seeds 0-1 | 31 | yes | 0 | REJECTED (intervention INCONCLUSIVE) | An object-path type the evidence lacks; the ablation run exercises `observe` with `replaced`. Wall 448 s in process vs 475 s through O2; CPU 858 s vs 79 + 780 s |

**The committed evidence predates the head's O2 code.**
* All six committed configuration JSONs record the transport schema `b07bba4a...`, which is `remote_protocol` at
  921505060. They were written 13:48-15:40Z.
* The O2 code then changed:
  * f3a75aeba (14:48): checkpoint bytes dropped and slots released;
  * febf6ca60 (15:06): initial checkpoints regenerated in the learner process; schema `c0e98afd...`, unchanged to
    fe86d5bcc.
* The 15:40 cam60-thermal file is still `b07bba4a`: the process had loaded the earlier code.
* The scale runs (16:05 / 16:36) are at the head's O2 code but compare single rollouts only.
* My three re-runs are at the head schema and are bit-equivalent. Even so, the equivalence evidence that registration
  cites must be regenerated at the registration commit, per D6-106 ("a registration prerequisite"); my three re-runs
  do not replace that.

Coverage note: every evidence configuration is REJECTED, so no VERIFIED path has been compared end to end through
the learner process. With `full=True`, however, every check's statistics are computed and compared. The committed
wm_dreamer configuration uses PHASE2_HP, not the registered `DreamerHParams()` defaults. It is the same code path,
but a default-configuration case would make the evidence match the registered arm.

### 4. O1 guards against a temporary root (`guard_bypass.py`)

| attempt | result |
|---|---|
| eval receipt present; registered run on the same root | refused |
| eval receipt present; **registered run given `--sealed-root <other dir>`** | **allowed**: `Ctx` accepts any `--sealed-root` for non-smoke runs |
| smoke run through **a symlink to the (stand-in) real root** | **allowed**: `is_real_root` uses `abspath`, not `realpath` |
| salt held in a variable whose name lacks "SALT" | allowed (the check is a heuristic; acceptable if stated) |
| live training run started with `--role primary` | detected by the mint |
| live training run started with **`--role=primary`** | **not detected** by the mint's argv scan. The mint's manifest check (every run `completed`, records unchanged) still refuses if that run changed its state |
| mint without `--require-pushed` | allowed. Git order (manifest pushed before the mint) is not enforced by default |
| training started during a mint's world selection | allowed. `sets/` (the "mint has started" marker) is created only after selection; the salt is read before |

Fail-closed behaviour that holds:
* the receipt check;
* every run must be `completed` and match the committed manifest (checkpoint list, kept bytes, run-record hash);
* blocks are never re-minted;
* salts are never re-generated;
* the receipt is written last;
* seeds are top-bit;
* disjointness is re-checked.

### 5-6. Keying, ledger, imports

These were read in the code (`protocol.init_tag` / `candidate_tag`, `phase3_driver.check_ledger` and `kept_blob`) and
run (the import check, `MODS []`), as summarised in the table.

* **The CRN statement in the review.** Candidate tags carry the checkpoint (`ppo@1000000`), so y_k and y_0 share no
  keys. This matches D6-106's ruling (no CRN assumed; y_0 is the D3 frozen-control table).
* **Scorer checks.** `kept_blob` checks bytes against `state.json`. The scorer should also check them against the
  checkpoint manifest recorded in the mint receipt. Otherwise a consistent post-mint edit of state and bytes would
  pass.

### 7. The not-built list

* **Discovery-registry records** (Phase 2 wrote a candidate, an outcome and a verified record per claim): build them
  before registration.
  * They are the programme's record of discoveries; the Observatory and later D4 / D5 depend on them.
  * Their writer is part of the scoring code that the registry's `training_code_trees` / protocol sha bind.
* **Descriptive D1 / D2:** an allowed cut. Decide it before registration. If it is kept, build it before registration
  for the same reason.
* **The compute-normalised view** (1.6 item 5): its numbers come from the run states and manifests already
  recorded. Fix its formula in the draft before registration, and the code before the results.
* **The report renderer:** before the results review, as long as it only formats the contrast and score JSON.
* **Already ruled:** the contrast inference redesign and its re-validation (D6-108) before registration. The build's
  swappable `inference` interface is in place (`test_the_inference_method_is_one_swappable_component`).

## Required before registration

1. **Guards.**
   * A registered run ignores or refuses any `--sealed-root` other than `protocol.SEALED_ROOT`.
   * `is_real_root` uses `realpath`.
   * The mint's process scan parses `--role=` (better: a pid / lock file per training run).
   * `--require-pushed` is mandatory for non-smoke mints.
   * The mint writes a "minting" marker that the training guard checks, before it reads the salt, and re-checks for
     live training before it writes.
2. **O2 statement.** Correct deviation 1 (UNIX sockets, UDP and signals are open). Either add a socket / kill filter,
   or obtain the lead's explicit acceptance with the CAM audit statement.
3. **Config check.** Assert that `config_json` equals the training pool's `cfg_json`.
4. **Scorer.** Check kept checkpoints against the mint receipt's manifest.
5. **Equivalence evidence at the registration commit.** Re-run `o2_equivalence.py` there: every configuration,
   including at least one VERIFIED path and the registered `DreamerHParams()` wm_dreamer. The committed evidence was
   produced with an earlier O2 code.
6. **Not-built items.** Discovery-registry records; the D1 / D2 decision; the compute-normalised formula; the contrast
   inference redesign (D6-108).

## Nice to have

* Apply `restrict()` (read the pool, not `evaluator/`) to training processes too.
* An equivalence configuration with a VERIFIED outcome (e.g. a reference controller arm through the learner process),
  and one with the registered `DreamerHParams()` wm_dreamer.
* Default the mint's collision scan root to `/workspace/crucible6-runs` for registered mints.
* Pick the evaluator's output names so that, during a unit, they do not encode the type being scored.

## Reproduction

The scripts are in `docs/reviews/rev_phase3_build_evidence/`:

| script | what it does |
|---|---|
| `o2_probe.py` (+ `o2_probe_child.py`) | Landlock and channel probe |
| `o2_fd_env.py` | fds and environment of a real LearnerProcess |
| `guard_bypass.py` | O1 bypass attempts on temporary roots |
| `o2eq_rerun.py` | equivalence re-run |

The import check is the same `phase3_driver.main([... 'train' ...])` call as `test_training_entry_point_imports_*`,
run from a scratch git copy of fe86d5bcc.
