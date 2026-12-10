# Team K critique of D: the T2-TAPE benchmark (Tier 2) and the EGL learner

**Verdict (same-family critic):** the headline number is real and reproduces. It is not evidence for a *neural*
discovery mechanism, and "every control ≤ 0.01" is not a fair fight. Keep T2-TAPE as a sanity test with the presets
added below. Re-label EGL v0 as a symbolic enumerative baseline, not a DNI architecture result.

**What it rests on:**
- the numbers reproduce;
- a learner with no neural network and no gradient reproduces them;
- the held-out test is a 10-bit identification problem that one tape solves;
- the result depends on a curriculum property that the structure generator guarantees;
- the strongest neural in-context control I could build fails at matched data. It scores held-out h3 0.000 over 3
  seeds and does not fit trained d2. With 113× more training programs (privileged) it learns depth 1 (0.998) but
  nothing deeper (d2 0.001).
- a control with EGL's module class, curriculum and hard test-time search, but gradient-learned structure (`cmod`),
  also fails: h3 0.002, 0/10 modules aligned. EGL's real edge over neural learners is fitting one table at the output
  end, which sidesteps an exact zero-first-order-gradient barrier (`grad_check.py`).

**Who wrote this:** team K, a same-family critic (Claude); no external reviewer.

**Sources and method:**
- Read D's primary artefacts only: `tier2/*.py`, `TIER2.md`, `learner/egl.py`, `learner/geometry.py`, `run_t2.py`,
  `PROPOSAL_D1.md`, `SYNTHESIS.md`, `FAILED.md`, `runs/*.json`, and D's 31 records in `LOG.jsonl`.
- D's files were imported or read, never modified.
- All runs on CPU 55, one thread, dev seeds, discovery mode.
- Evaluation type for every number: `dev_stream`, `synthetic_proxy`.
- Retrieval: EGL, TableEGL and the in-context model answer from learned state plus the k adaptation tapes. None of
  them stores stream tapes at test time; EGL's pending store is empty at the end of calib runs.

---

## 1. Kill argument

**The claim under attack.** H-C1 / H-C1a: "a learner discovers unknown reusable nonlinear mechanisms without a
layout and composes them": held-out depth-3 0.977 from 8 examples, with every control ≤ 0.01.

**The argument.** What T2-TAPE calib measures is whether enumerative program synthesis over the generator's own DSL
works once three conditions hold. The same team chose all three, and each one is load-bearing.

1. **The primitive class is handed over, and the neural module is decorative.**
   - Every accepted growth event in D's runs came from growth level 0 (`prefix + NEW`): 40/40 calib, 39/39 shuffled,
     42/42 mem3k (`recompute.py` §4).
   - At that level the hypothesis is chosen by `_table_screen`, an exact majority-vote lookup table over the 216
     radius-1 windows. That is precisely the generator's rule class (`random_permutive_rule`, `apply_rule`).
   - The gradient-trained hypotheses (`NEW + suffix`, levels 1-3) never won.
   - **TableEGL** (`table_egl.py`) is D's EGL with the module replaced by a 216-entry count table: no network, no
     gradient, level 0 only. It reproduces EGL on 5 seeds:

     | learner | h3 | h2 | hmacro | hlate | hprim | h4macro | trained d3 | modules aligned | CPU-s / seed |
     |---|---|---|---|---|---|---|---|---|---|
     | EGL | 0.975 | 0.985 | 0.965 | 0.969 | 0.995 | 0.943 | 0.971 | 8/8 | 75 |
     | TableEGL | 0.979 | 0.987 | 0.968 | 0.974 | 0.995 | 0.931 | 0.976 | 8/8 | 18 |

     Source: `runs/kshot_calib.json`, `summarize_kshot_output.txt`; LOG c41428d87775 (TableEGL), 0d05ca9494b2 (EGL
     rerun).
   - Off by one radius, the result is gone: D's own `egl_r2` run (79ff5f2db2d8) learned 0 modules and scored ≈ 0
     everywhere.

2. **The held-out test is identification, not learning.**
   - Adaptation scores at most 1,110 programs, i.e. ≤ 10.1 bits. Eight tapes carry 248 bits; one tape carries 31.
   - Held-out score does not depend on k from k = 1. For EGL, h3 is 0.975 at k = 1 and 0.975 at k = 8; h2, hlate and
     hprim are identical too. Only hmacro and h4macro need 2-4 tapes (0.899 and 0.884 at k = 1).
   - With the true tables, **one 12-token tape uniquely identifies every held-out program among all 4,680 programs of
     depth ≤ 4 over the 8 true primitives**: mean number of programs tied at the best score 1.000, ceiling 1.000 on
     every group, 5 seeds (`kshot.py`).
   - So "from 8 examples" says nothing about sample efficiency. The held-out number is (library accuracy)^depth.
     All the learning happened in the stream: 3,072 tapes, 36,864 labelled tokens.

3. **The curriculum makes every unknown appear at the output end.**
   - `_structure` forces each late primitive into exactly one trained program in last position, the `(a, q)` form,
     in 5/5 seeds. Latent primitives are drawn into last position 1-4 times.
   - `newfirst` (`t2_newfirst.py`) keeps the generator and changes only *where* unknown primitives sit in trained
     programs: first position only. Result:
     - EGL finds 4/8 primitives (only the shown ones); h3 0.166, hprim 0.009, late 0.000 (3 seeds).
     - TableEGL gives the same numbers.
     - So does D's ORACLE-LAYOUT NMN, with programs given: hprim −0.009, h3 0.170, late 0.016.
     - LOG 8ae09eb3aae9 / 7b4965e09491 / fa5888f8aee9; `runs/newfirst.json`.
   - The latent primitive is still identifiable in principle in `newfirst`: a radius-1 permutive rule on a cyclic tape
     has about one preimage per output tape. So the discovery the benchmark rewards is "fit the residual table at the
     output end of a known prefix". It is not latent-mechanism inference.

**Why "every control ≤ 0.01" does not rescue it.**
- The ≈ 0 controls never had the module class, the curriculum *and* the test-time search together.
- Most of them cannot fit their own training tasks:
  - conv_joint: d1 0.385, d2 0.033;
  - soft_modular_joint: d1 0.133;
  - mlp_joint: d1 0.002.
- The benchmark is built so that balanced permutive rules have no low-order statistics, which is what defeats gradient
  learning. A control at ≈ 0 therefore measures that design choice, not EGL's compositional ability.
- Calibration-point brittleness, from D's own records:
  - 5 % label noise: h3 0.20 (f3446188a04a);
  - 32 tapes per task: 0 modules (54318defb76f);
  - V = 8 at 96 tapes: h3 0.02 (e7621459f2ef).

**What survives.**
- T2-TAPE is a clean separation between memorisers (they need ~V^(2d+1) patterns) and a learner that owns the right
  DSL.
- EGL v0 is a correct, cheap, exactly retaining *symbolic* baseline: it forgets 0.
- The DNI question, whether a learner can get the DSL without being handed its class, is untouched by this result.

## 2. Prior art (identifiers verified by fetching the arXiv / DOI record; see the end of this section)

**EGL's held-out mechanism is modular meta-learning's test-time structure search.**
- Alet, Lozano-Pérez & Kaelbling, *Modular meta-learning*, CoRL 2018, arXiv:1806.10166.
- It learns a set of neural modules from training tasks (BounceGrad: simulated annealing over structures plus SGD on
  modules). For a new task it freezes the modules and searches combinatorially over compositions using a few examples.
- Its body reports almost perfect recovery of the generating primitives on sum-of-functions tasks.
- Verifiable delta for EGL:
  - the module count is not fixed in advance (Alet fixes it);
  - modules are grown one at a time from a sequential task stream with an accept test and frozen;
  - the search is exhaustive enumeration instead of annealing;
  - deferral.

**EGL's growth and macros are library learning.**
- DreamCoder: Ellis et al., arXiv:2006.08381. Wake-sleep: program search, library compression, recognition model.
- Stitch: Bowers et al., POPL 2023, arXiv:2211.16605.
- LILO: Grand et al., ICLR 2024, arXiv:2310.19791.
- EGL's `_mine_macros` (a sub-program used by ≥ 3 contexts) is a frequency special case of their compression, with no
  refactoring.
- The one real delta: DreamCoder's base primitives are given, while EGL *learns* them from residual data. On T2-TAPE
  that learning is a count table (§1.1), so the delta is in principle, not in evidence.
- Neural-guided enumeration over a DSL (DeepCoder: Balog et al., arXiv:1611.01989) is the amortised form EGL v1
  plans.

**Module networks and learned structure.**
- Neural Module Networks: Andreas et al., arXiv:1511.02799. Layout given; this is D's ORACLE-LAYOUT arm.
- Routing networks: Rosenbaum et al., arXiv:1711.01239.
- Modular Networks, EM over discrete module choice with a fixed module count: Kirsch et al., NeurIPS 2018,
  arXiv:1811.05249.
- Bahdanau et al., ICLR 2019, arXiv:1811.12889: module networks with given tree layouts generalise systematically;
  induced layouts often do not. This is consistent with D's soft-modular finding (F-D-1).
- Mendez & Eaton, ICLR 2021, arXiv:2007.07732: lifelong assimilation / accommodation with conditional expansion. This
  is the closest lifelong analogue of explain-then-grow ("assimilate first, add a component only if it helps").

**Meta-learned compositional generalisation.**
- Lake, NeurIPS 2019, arXiv:1906.05381.
- Lake & Baroni, *Nature* 623:115-121 (2023), DOI 10.1038/s41586-023-06668-3. MLC: a standard transformer meta-trained
  on episodes from many random grammars generalises systematically *in context*. The compositional structure comes
  from the *distribution of training grammars*.
- Conklin et al., ACL 2021, arXiv:2106.04252.
- Schug et al., ICLR 2024, arXiv:2312.15001. Modular hypernetwork learners provably identify the modules, and
  generalise to exponentially many combinations from linearly many tasks, iff the training tasks have *compositional
  support* (every module appears) and *connected support*, without over-parameterisation.
  - T2-TAPE's stream plausibly satisfies both.
  - Their composition is a linear mixture in parameter space, not sequential.
  - This is the theory that predicts whether a meta-learned neural control *could* close the gap (§5).

**ARC-style solvers.**
- Chollet, arXiv:1911.01547.
- Test-time training: Akyürek et al., arXiv:2411.07279 (v1 title "…for Abstract Reasoning"; v2 "…for Few-Shot
  Learning"). 53.0 % on ARC public validation with an 8B model, 61.9 % when ensembled with program synthesis.
- CodeIt: Butt et al., ICML 2024, arXiv:2402.04858.
- The ARC lesson is the same split: DSL program search wins where the DSL fits, neural TTT where it does not, and the
  ensemble beats both. My in-context control includes the TTT variant.

**The generator itself.**
- T2-TAPE primitives are permutive one-dimensional cellular automata: Hedlund, *Math. Systems Theory* 3:320-375
  (1969), DOI 10.1007/BF01691062.
- A depth-d program is a radius-d CA.
- CNNs represent and learn CA rules: Gilpin, *Phys. Rev. E* 100, 032402 (2019), arXiv:1809.02942.
- I found no published benchmark that uses compositions of permutive CA with latent primitives and opaque contexts.
  The benchmark design looks novel. The learner's mechanism does not.

**Verification.** All 19 identifiers above were fetched by identifier (not title) on 2026-12-10 and matched the
claimed title and first author. The only change is #2411.07279's v2 title.

## 3. Validity audit

### 3.1 Leakage between training and held-out compositions
- **None found.**
  - `make()` asserts that held-out programs are absent from the stream (`trained_progs` check).
  - The held-out adaptation, val and test tapes come from separate named RNG streams (`adapt`, `val`, `test`).
  - The harness adapts a `deepcopy` per held-out capability.
- **Overlap by design.**
  - Held-out h3 triples share trained pairs.
  - h2 includes reversals of trained pairs.
  - hmacro and h4macro contain the trained macro pair.
  - This is the intended compositional overlap, not leakage.
- **The h4macro group is coupled to EGL's hyper-parameters.**
  - Depth 4 = EGL's d_max + 1. It is reachable only through a macro.
  - The generator's `macro_uses = 4` (plus the d2 task itself) exceeds EGL's `macro_min = 3`.
  - D's PROPOSAL calls this "by construction of the search budget". It should not be read as a capability.

### 3.2 Privileged information
- **Opaque context code: clean.**
  - The codes are random draws from `_rng(seed, "ctx")` with no structure.
  - Held-out codes never occur in the stream.
  - Recurrences share a code, which is the intended "same task" signal.
- **Curriculum and structure generator: privileged in a learner-specific way.**
  - Phase 1 shows the 4 *shown* base primitives alone, which seeds the library.
  - `_structure` forces every latent primitive to be paired with a shown one ("otherwise it is not identifiable from
    the stream"). The identifiability notion is EGL's: known prefix, then fit the last step.
  - The late tasks always include `(a, q)`.
  - `newfirst` (§1.3) shows the result exists only in this regime. `shuffled` keeps the late tasks last and keeps the
    `(a, q)` forms, so it does not test this.
- **Declared geometry.**
  - Locality is public, and `scrambled` + `eglg` (geometry discovery) is a genuine, well-designed answer.
  - It still assumes that all mechanisms share one 1-D order of radius-1 windows. That is again the generator's class.

### 3.3 Did the controls get comparable inductive bias, data and compute?

| arm | module class = generator? | curriculum used? | discrete test-time search? | fits its own trained d2? | held-out h3 |
|---|---|---|---|---|---|
| EGL / TableEGL | yes (radius-1 table) | yes (sequential) | yes (≤ 1,110 programs) | 0.99 | 0.975 / 0.979 |
| oracle_nmn | yes | n/a (programs given) | n/a (program given) | 1.00 | 1.00 |
| soft_modular_joint | yes | **no** (i.i.d.) | **no** (psi fit) | **0.002** (d1 0.133) | 0.001 |
| conv_joint / ftall | no (4-layer conv) | no | no | **0.033** | 0.003 / 0.001 |
| conv_replay / fresh | no | sequential | no | 0.011 / 0.048 | ≈ 0 |
| kNN / RF ridge r1-r3 | memoriser | n/a | n/a | ≤ 0.156 | ≤ 0.002 |
| ICM matched v2 (this critique, §5) | no (generic) | yes (stream order) | no (in context) / TTT | 0.000 | 0.000 / 0.000 (+TTT) |
| ICM privileged (diagnostic) | no | depth curriculum | no | 0.001 | −0.004 |
| cmod (this critique, §5) | **yes** | **yes** (stream order) | **yes** (depth ≤ 4 enumeration) | 0.004 | 0.002 |

- **Data.** Equal across arms: the same 3,072 stream tapes and the same 8 adaptation tapes.
- **Compute.** EGL used 75 CPU-s per seed (my rerun). The conv controls used about 190 s. My in-context control used
  485 s per seed (6.5× EGL), 1,510 s for the privileged diagnostic, and `cmod` 1,200 s (16× EGL).
- **No control had all three of EGL's ingredients.**
  - The one that shares the module class (soft_modular_joint) was trained i.i.d. without the curriculum, and never
    fit d1.
  - H-C1b ("discrete search, not the module class, is what matters") therefore rests on a control that failed to
    learn its training tasks. It is untested, not supported.
  - I ran that fair test: a Mendez-style *curriculum* soft-modular learner with EGL's module class and EGL's hard
    test-time search (`cmod.py`, 20 CPU-min, 1 seed; §5).
    - It also fails: 0/10 modules aligned, held-out h3 0.002.
    - So H-C1b's direction holds (gradient-learned structure fails). Its stated reason ("discrete search is what
      matters") does not: the hard search was present, and the modules were wrong.

### 3.4 Recomputed load-bearing numbers (`recompute.py` → `recompute_output.txt`; `kshot.py` → `runs/kshot_calib.json`)

| number | D's claim | recomputed | source |
|---|---|---|---|
| EGL held-out h3, calib, 5 seeds | 0.977 | **0.9769** from D's JSON. Per seed 0.971 / 0.972 / 0.964 / 0.997 / 0.982. Rerun of D's code through D's harness: **0.975** (min 0.955). | `D/runs/t2_egl_calib.json`, LOG 187d308d241c; `K/D/runs/kshot_calib.json` |
| best non-oracle control on held-out composites | ≤ 0.01 | **true for seed means** (max +0.006, conv_joint_ftall h2). Max single seed +0.015 (rf_r2, hlate). **Not true for hprim:** knn_r1 0.297. | `D/runs/t2_*_calib.json` |
| EGL modules aligned to true primitives | 8/8, every seed | **8/8**, every seed, in the rerun. TableEGL also 8/8. | `K/D/runs/kshot_calib.json` |

Small rerun drift (seed 2 h3: 0.955 vs D's 0.964) is consistent with nondeterministic Adam fits. The seed mean holds.

## 4. Simplest explanation

**Count, then enumerate.**
1. A depth-1 task gives a 216-entry radius-1 table by majority vote.
2. A task with one unknown step at the output end gives a table of `y` against the hard output windows of the
   best-scoring known prefix.
3. Freeze the tables and enumerate all ≤ 3-symbol programs over them; macros extend this to depth 4.
4. On a held-out task, pick the program with the highest likelihood on any single tape.

`TableEGL` is exactly this. It has no parameters that are trained, takes 18 CPU-s per seed, and matches EGL on every
group (§1.1). The held-out score is then set by per-step table accuracy compounded over depth (trained d1 0.998 →
held-out h3 0.979 for TableEGL).

**Why everything else fails: one fact predicts every arm.**

A balanced permutive rule passes *exactly zero* first-order signal to any one input position while its other inputs
are uncertain. `grad_check.py` shows this for all 8 primitives:
- the simplex-projected Jacobian of the output distribution w.r.t. any one input distribution is 2.8e-17 at uniform
  neighbours;
- it is 0.83 with one-hot neighbours.

So first-order gradient signal reaches only the **last** unknown step of a chain, and only when the steps before it
are known and sharp. Higher-order escape is possible in principle, but it is slow; within the budgets used here none
was seen. That predicts every result:

| arm | outcome | how the fact predicts it |
|---|---|---|
| monolithic conv / MLP / soft-modular / ICM | do not fit *trained* d2 (≤ 0.05) | no unit before the last gets a first-order signal (monolithic analogue: the composite has no low-order correlations) |
| privileged ICM | learns depth 1 in context (0.998), nothing deeper (d2 0.001) | despite 3,174 training programs and unlimited tapes |
| ORACLE-LAYOUT NMN | 1.0 on calib; fails on `newfirst` (hprim ≈ 0, h3 0.17) | every latent appears last somewhere in calib, never in `newfirst` |
| EGL's `NEW + suffix` hypotheses | never accepted (D-F3) | 40/40 growths are `prefix + NEW` |
| EGL | succeeds | the curriculum feeds it exactly the one learnable form |

Memorisers, separately, need ~V^(2d+1) patterns.

So T2-TAPE's ≈ 0 for neural controls is a property of the chosen primitive family, an optimisation barrier. It is not
a measurement of compositional generalisation. No representation is learned anywhere in the winning pipeline.

## 5. Strongest neural control: in-context meta-learned tape transformer (ICM)

**Question.** Can a neural network that is told nothing about programs, primitives, depth or radius, and is
meta-trained to map *(the task's example tapes + a query tape) → output*, infer held-out compositions in context?
This is MLC-style meta-learning (Lake & Baroni 2023) plus the ARC test-time-training trick (Akyürek et al. 2024).

**Model** (`icm.py`, about 250 k parameters at d = 64 with 4 blocks; about 370 k with 6 blocks).
- Token = E_in[x] + E_out[y]. Query tokens get an "unknown" output embedding.
- Each block, pre-LayerNorm residual:
  1. a circular conv of kernel 3 inside each tape;
  2. multi-head attention over all tokens of the episode, with no absolute positions (support tokens see the
     support; each query tape sees the support and itself);
  3. an MLP.
- The model is translation-equivariant and invariant to permutations of the support set. Its receptive field grows by
  1 per block, so it can read any support window.
- It uses the public tape format exactly as the conv controls and EGL do, and nothing else.

**Regimes** (D's harness and generator, unmodified; held-out support = the 8 adaptation tapes):

| regime | data | label |
|---|---|---|
| matched v1 | the 3,072 stream tapes (28 programs); contexts unlocked in stream order (the curriculum); model selection on trained capabilities' VAL split | fair control |
| matched v2 | as v1, plus **task augmentation from public symmetries only**: conjugate each episode's task by a random symbol permutation and mirror the tape. This yields again a balanced permutive-CA composition and up to 1,440 distinct variants of every training function. 4 queries per episode. | fair control |
| + TTT | a copy fine-tuned for 30 steps on leave-one-out episodes built from the same 8 tapes | fair control |
| privileged | fresh tapes from the TRUE tables for every program of depth ≤ 4 over the 8 primitives, except the 26 held-out programs (3,174 programs with no adjacent repeat); depth curriculum; 6 blocks | **diagnostic only** (oracle data) |

**Results** (chance-normalised; held-out = never-trained programs; support = their 8 adaptation tapes).

| regime | seeds | CPU / seed | d1 | d2 | d3 | h2 | h3 | hmacro | hlate | hprim | h4macro | LOG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| matched v1 (pilot, 4 blocks, 2 queries) | 0 | 240 s | 0.211 | 0.019 | 0.000 | −0.001 | −0.010 | 0.004 | 0.002 | 0.009 | −0.001 | – (FAILED K-D-F1) |
| **matched v2** (4 blocks, 4 queries) | 0,1,2 | 485 s | 0.301 | 0.000 | −0.001 | 0.002 | **0.000** | 0.002 | 0.001 | −0.004 | −0.005 | ca2212881385 |
| matched v2 **+ TTT** | 0,1,2 | +36 s | – | – | – | 0.007 | 0.000 | 0.000 | 0.000 | 0.157 | −0.002 | ca2212881385 |
| matched + symmetry augmentation | 0 (killed at 173 s) | – | loss at chance (1.79) for 1,750 steps | | | | | | | | | – (FAILED K-D-F2) |
| privileged (6 blocks, 3,174 programs, unlimited tapes) | 0 | 1,510 s | **0.998** | **0.001** | −0.002 | 0.013 | −0.004 | −0.009 | 0.006 | −0.002 | −0.008 | c5f4957d887a |
| privileged + TTT | 0 | +59 s | – | – | – | 0.007 | 0.005 | −0.001 | 0.006 | 0.260 | −0.004 | c5f4957d887a |
| *reference:* EGL (rerun) | 0-4 | 75 s | 0.997 | 0.989 | 0.971 | 0.985 | 0.975 | 0.965 | 0.969 | 0.995 | 0.943 | 0d05ca9494b2 |
| *reference:* knn_r1, 8-shot (D) | 0-4 | 1 s | 0.998 | 0.010 | 0.001 | 0.003 | −0.001 | −0.005 | 0.002 | 0.297 | −0.001 | af1bfa5961ef |

**Verdict on the neural control: it does not close the gap.**
- At matched data the in-context model is ≈ 0 on every held-out composite (h3 0.000, 3 seeds).
- With TTT it reaches hprim 0.157, which is below the 8-shot window kNN (0.297).
- It does not even fit its *trained* depth-2 tasks (0.000), so held-out ≈ 0 is not a generalisation result either.

**The privileged diagnostic is the informative row.**
- It had 113× more distinct training programs than the stream, fresh tapes at every step and 20× EGL's compute.
- It learned in-context identification of depth-1 rules within about 750 steps (d1 0.998).
- Once depth-2 programs entered the curriculum it never reduced their loss below about 1.46 nats (chance 1.79) in
  7,000 further steps.
- So the bottleneck is not data or task diversity at this compute. It is the zero-first-order-signal barrier of §4,
  which any gradient-trained network faces on T2-TAPE.

**How hard I tried.**
- An architecture built for the data format: translation-equivariant, invariant to the order of the support set,
  local conv plus global attention, receptive field ≥ depth.
- The stream curriculum and val-based model selection.
- Two depths: 4 and 6 blocks.
- 2 and 4 queries per episode.
- ARC-style leave-one-out TTT.
- A public-symmetry task augmentation, which failed.
- A privileged-data ceiling run.
- Total about 70 CPU-min.

**Not tried.**
- Models above about 0.4 M parameters.
- Hours of training.
- Curricula over intermediate supervision.
- Explicit high-order (product) features.

The barrier argument predicts that only the last of these would help quickly. A network with multiplicative window
features is a table learner by another name, which brings back objection 1.

**Comparable-bias control (`cmod.py`; LOG 5532e1e0e553).** It shares everything with EGL except the
explain-then-grow machinery:
- EGL's exact module class, with a bank of 10 modules (the true count, 8, is not given);
- 3 slots plus an identity option;
- the same stream in the same order;
- Mendez & Eaton assimilation (structure only) and accommodation (modules plus all structures, joint replay of all
  data so far), with random hard structure initialisation and an entropy push toward one-hot;
- at test time, EGL's own hard enumeration over all programs of depth ≤ 4 on the 8 shots.

Run: 1 seed, 20 CPU-min of training (16× EGL).

| readout | held-out h3 | h2 | hprim | trained d1 | trained d2 | modules aligned ≥ 0.9 |
|---|---|---|---|---|---|---|
| hard search | 0.002 | 0.001 | −0.003 | – | – | 0 / 10 |
| psi fit | 0.004 | 0.005 | 0.003 | 0.198 | 0.004 | 0 / 10 |

- Task 1 alone reached train accuracy 0.92. Shared-module interference then erased it, and every module's best match
  to a true primitive is about 0.2 (chance).
- This is the fair version of D's H-C1b test, and the direction holds: gradient-learned structure over the right
  module class fails even with the curriculum and the hard search.
- The cause is the §4 barrier, not the absence of discrete search: the search had nothing correct to search over.



## 6. Ranked objections and the cheapest resolving experiment for each

Ranked by how much each objection, if it stands, changes what the lab should believe. Status: **[shown]** means
demonstrated here with a run; **[open]** means argued only.

1. **[shown] The neural module is not load-bearing; the module class is the generator's.**
   - Evidence: TableEGL equals EGL (§1.1); 40/40 growth events used the exact table screen; `egl_r2` gives 0
     modules.
   - *Cheapest resolving experiment:* D's H-C3, EGL on the `mnist` preset (generator ready).
     - A count table cannot read digit images without a perception front end, so a positive EGL result there would be
       the first evidence that the neural part does work.
     - The matching symbolic control is TableEGL behind an unsupervised digit clusterer (k-means, 6 clusters, on
       stream images): a few CPU-min per seed.
2. **[shown] The held-out "8 examples" is a ≤ 10-bit identification, and k = 1 suffices.**
   - Evidence: §1.2. The learning happens on 3,072 stream tapes.
   - *Cheapest resolving experiment:* none needed. Re-state H-C1a as "library discovered from 28 trained programs ×
     96 tapes; held-out programs identified from 1 tape". Report held-out vs k and vs stream tapes per task (D's
     lowdata = 32 tapes gives 0).
3. **[shown] The discovery only works for unknowns at the output end, a regime the structure generator guarantees.**
   - Evidence: `newfirst` gives 4/8 primitives and h3 0.17 for EGL, TableEGL *and* ORACLE-LAYOUT.
   - *Cheapest resolving experiment:* add an inversion step for `NEW + suffix` hypotheses: enumerate the ≈ 1
     preimage per tape of a known permutive suffix, then count the table. This is about 30 lines in TableEGL,
     roughly 1 CPU-min. Make `newfirst` a standing preset next to `shuffled` / `scrambled`.
4. **[shown, partly answered] D's controls lacked comparable inductive bias, so "every control ≤ 0.01" was not a fair
   fight.**
   - D's only same-module-class control was trained i.i.d., had no hard test-time search, and failed d1 (0.133).
   - My fair version (`cmod`: same class, same curriculum, same hard search) also fails (h3 0.002, 0/10 aligned;
     1 seed). This *supports* EGL's advantage over gradient-learned modularity, but for the barrier reason of §4, not
     because of discrete search.
   - *Cheapest resolving experiment:* run `cmod` on seeds 1-4 (20 CPU-min each). Report trained-task fit next to
     held-out for every control, and drop controls that cannot fit their own training tasks from "control ≤ x"
     claims.
5. **[shown/partly] A generic neural in-context learner does not close the gap at matched data.**
   - Evidence: §5. Matched h3 0.000 (3 seeds); +TTT hprim 0.157 < kNN 0.297. Privileged: depth 1 only.
   - *Cheapest resolving experiment:* the curve of ICM held-out vs number of distinct training programs (28 → 3,174)
     at fixed CPU, i.e. EGL's task-count efficiency against in-context learning. This is the one comparison where
     EGL could own a genuine advantage.
6. **[shown by D] The result is brittle at the chosen calibration point.**
   - 5 % noise: h3 0.20.
   - 32 tapes per task: 0.
   - V = 8 at 96 tapes: 0.02.
   - *Cheapest resolving experiment:* D's planned H-C4 (pooled MDL with an error model) on `noisy` / `lowdata`, 3
     seeds. TableEGL with Laplace-smoothed counts and a likelihood-ratio accept test is the matching symbolic
     control.
7. **[open] The same team designed the benchmark and the learner.**
   - Several couplings: h4macro ↔ macro_min; d_max ↔ trained depth; growth forms ↔ `(a, q)` tasks.
   - *Cheapest resolving experiment:* freeze T2-TAPE v1. Let a team that has not read `egl.py` (J or K) set the
     sealed preset parameters (radius mix, unknown positions, noise). Report EGL on that preset with sealed seeds.


## 7. Proposed registry edits (for the coordinator)

Proposed edits only; the coordinator decides.

- **HYPOTHESES.md H-C1 / H-C1a.** Keep "supported (discovery)" and add the scope:
  - "on T2-TAPE calib only: module class = generator class (radius-1 tables), unknown primitives appear last after
    known ones, noise-free, 96 tapes per task;
  - a no-network counting-table EGL (K-D TableEGL) reproduces it, so the neural module is not load-bearing;
  - the held-out score is flat from k = 1 tape;
  - in the `newfirst` variant EGL finds 4/8 primitives (h3 0.17)."
- **HYPOTHESES.md H-C1b.** Keep the direction and replace the reason.
  - Gradient-learned structure over EGL's module class fails *even with the curriculum and EGL's hard test-time search*
    (K-D cmod, LOG 5532e1e0e553, 1 seed: 0/10 modules aligned, h3 0.002).
  - The cause is the zero-first-order-signal barrier of balanced permutive rules (`grad_check.py`), not the lack of
    discrete search.
  - D's own control (d1 0.133, i.i.d.) could not show this.
- **FAILED_IDEAS.md (new entry, K-D).**
  - "Unknown primitives only in the first position of trained programs (`newfirst`): EGL, TableEGL and ORACLE-LAYOUT
    NMN all find only the shown primitives (h3 ≈ 0.17, hprim ≈ 0).
  - Gradient through a frozen permutive suffix does not identify the primitive before it, even when the layout is
    given. An explicit inversion (≈ 1 preimage per cyclic tape) is needed."
- **Standing controls for any Tier-2 claim.**
  - TableEGL (symbolic, no gradient).
  - Held-out vs k.
  - The `newfirst` preset.
  - A meta-trained in-context transformer (K-D ICM), with trained-task fit reported next to held-out.


## Files (all in `dni/teams/K/D/`)
- `PROMPT.md`: the brief, verbatim.
- `PROGRESS.md`: the stage log.
- `recompute.py`, `recompute_output.txt`.
- `table_egl.py`: TableEGL.
- `kshot.py`, `summarize_kshot.py`, `summarize_kshot_output.txt`, `runs/kshot_calib.json`.
- `t2_newfirst.py`, `run_newfirst.py`, `runs/newfirst.json`, `logs/newfirst.log`.
- `icm.py`, `run_icm.py`, `runs/icm_*.json`, `logs/icm_*.log`.
- `cmod.py`, `run_cmod.py`, `runs/cmod_calib_hard.json`, `logs/cmod_hard.log`; smoke test `runs/cmod_calib_smoke.json`.
- `grad_check.py`, `grad_check_output.txt`.
- `record_k.py`: LOG records c41428d87775, 0d05ca9494b2, 7b4965e09491, 8ae09eb3aae9, fa5888f8aee9, c5f4957d887a,
  ca2212881385, 5532e1e0e553.
- `FAILED.md`.
