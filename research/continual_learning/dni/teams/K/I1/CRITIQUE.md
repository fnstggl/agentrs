# Team K critique of I1: LIBRA (and EGG)

**Verdict (same-family critic):** reject LIBRA as a DNI architecture candidate. Keep its compute-matched evaluation
framing.

**Why:**
- The headline depth-3 result (libra_c 0.78 vs equal-compute oracle raw memory 0.20) reproduces exactly.
- It is mostly explained by a reuse-weighted cache of the learner's own past solved programs:
  - with the MDL abstraction step disabled, the cache alone reaches **0.71**;
  - on the *first* occurrence of each depth-3 concept, the cache alone matches libra_c exactly (0.65 vs 0.65).
- The baseline it beats is defined so that it may not store its own answers.
- Nothing in LIBRA learns a representation.
- EGG has no evidence at all.

**Who wrote this:** team K, a same-family critic (Claude); no external reviewer.

**What it rests on:**
- I1's primary artefacts (`PROPOSAL_I1.md`, `RESULTS.md`, `FAILED.md`, `toy_libra.py`, `grids.py`,
  `rawmem_sim.py`, `analyze.py`, `results/`).
- Four recomputation scripts and five ablation runs of under 1 minute each, all in this folder, on CPU 103 with one
  thread.

I1's files were only read or imported, never modified. Evaluation type for every number: `dev_stream`,
`synthetic_proxy` (the toy grid DSL), discovery mode.

---

## 1. Kill argument: LIBRA is irrelevant to developmental neural intelligence that learns representations

**The claim.** LIBRA stores the programs it has derived and retrieves them at inference. By the lab's own rules,
that is a memory system, not a learner of representations. Its own data show that the memory part, not the
abstraction part, produces the result.

**1. Nothing is learned except stored programs and counts.**
- The persistent state (PROPOSAL §1.1) is:
  - an append-only library of programs over a hand-given DSL;
  - an append-only cache of whole solved programs;
  - Dirichlet counts.
- The only learned *function approximators* are q_φ (§1.3.4) and the continuous leaves (§1.3.6). Both are
  marked "not implemented in the toy".
- The preamble (rule 9) says: "Parameter movement, more training steps or contextual memory are not learning
  claims."
- The preamble also says: "Report retrieval-enabled and retrieval-disabled results separately."
- LIBRA has no retrieval-disabled variant. Remove its library and cache and it *is* the frozen model: L3 0.00. So
  every gain LIBRA reports is a retrieval-on gain.

**2. The mechanism that works is a skill library, which is the baseline class the charter must beat.**

- **Cache alone reproduces the result.** I disabled `compress()` (no MDL abstraction at all; `ablate.py`). Every
  other part of libra_c is unchanged, on I1's exact worlds and streams. Depth-3 stream solve rate is **0.71 vs
  0.78** (paired +0.06, range [−0.06, +0.25], 5 seeds).
- **Remaining metrics (cache-only vs libra_c):**

  | metric | cache-only | libra_c | difference |
  |---|---|---|---|
  | retention L3 | 0.85 | 0.90 | +0.05 |
  | novel L2 | 0.85 | 0.85 | 0.00 |
  | all-level stream | 0.83 | 0.86 | +0.03 |
  | novel L3 | 9/13 probes | 12/13 probes | 3 probes |

- **First exposure.** On the first occurrence of each depth-3 concept, cache-only and libra_c both solve 13/20.
- **What the cache is.** A store of the learner's own verified solutions, retrieved as single tokens under a
  reuse-count prior. That is a Voyager-style skill library (arXiv 2305.16291) with an adaptor-grammar weighting.
- **What the charter says.** The CHARTER mission requires beating "the strongest frozen-model and memory-based
  alternatives". LIBRA's result is evidence *for* that alternative.

**3. The toy's success rests on properties a neural representation learner does not have.**
- **Exact verification.** A task counts as found when a program reproduces all 3 training grids bit-exactly. It
  counts as solved when all 5 test grids are exact.
- **A finite discrete primitive set equal to the generator's.** Same 16 operations (§3.2).
- **One composition operator, concatenation,** which is also the generator's only operator.
- **The search-reach argument does not carry over.** LIBRA's notion of "reach" is 2^K evaluations of a symbolic
  search. It has no counterpart in a network that maps inputs to outputs by gradient-trained features.
  - The proposal concedes this (§1.8 item 8): "continuous leaves carry the whole burden of representation learning
    and are untested."
  - The proposal also says (§3): "B is how A's leaves should be learned". B (EGG) has no code, no run and no number.

**4. Its own decisive tests cannot kill it against memory.**
- D1 kills LIBRA only if "frozen + raw memory with non-oracle retrieval matches LIBRA at equal compute for d ≥ 3".
- Raw memory is defined as unable to store derived results (§3.1 below). So at equal *per-decision* compute,
  any memoising system beats it on deep tasks. This holds by construction, and holds with or without abstraction.
- The criterion is therefore close to unfalsifiable on the question that matters: does LIBRA beat the
  **strongest** memory system?

**What survives the kill:**
- The *evaluation* argument (PROPOSAL §0.3): learned structure can beat perfect memory only through computation,
  so comparisons must be compute-matched and depth-resolved.
- The *diagnosis* that immutability does not prevent accessibility loss.
- Both are evaluation theory or known results (§2), not an architecture.

---

## 2. Prior art

Every identifier below was checked on the web on 2026-12-10, except those marked *unchecked*.

| work | id | what it already contains | LIBRA's delta |
|---|---|---|---|
| Levin (1973), universal sequential search | Probl. Inf. Transm. 9(3) (*unchecked*, no DOI) | search in order of 2^K · time | none; LIBRA's wake search is uniform-cost Levin search |
| Schmidhuber, Zhao & Wiering (1997), adaptive Levin search | DOI 10.1023/A:1007383707642 | shifting the search distribution over primitives according to success | none; this is I1's `prior` arm |
| Schmidhuber (2004), OOPS, *Mach. Learn.* 54:211–254 | arXiv cs/0207097 | frozen earlier solutions reused as prefixes. "we sacrifice half the total search time for testing (via universal search) programs that have the most recent successful program as a prefix. The other half remains for testing fresh programs" (abstract), which loses "at most a factor 2" (Obs. 3.5) | **LIBRA's accessibility guard (§1.5, half the budget under the learned prior, half under the birth prior, ≤ 2× its newborn self) is OOPS's time-sharing bound.** LIBRA states it as a mixture of priors instead of prefix vs fresh. I1 cites OOPS only for the `macro` baseline. |
| Dechter, Malmaud, Adams & Tenenbaum (2013), Exploration–Compression | IJCAI-13 pp. 1302–1308 (ijcai.org/proceedings/2013/196) | alternate grammar-guided exploration with compression of solutions into a stochastic grammar over typed combinators; bootstrapping needs easy tasks first | LIBRA's wake / sleep-A loop plus DM grammar is this. The curriculum dependence (I1 FAILED #5) is a known property. |
| Ellis et al. (2021), DreamCoder, PLDI | arXiv 2006.08381 | wake / abstraction-sleep / dream-sleep, frontiers, recognition model | LIBRA drops the only neural part (q_φ is not implemented) |
| Bowers et al. (2023), Stitch, POPL | arXiv 2211.16605 | corpus-guided, MDL-style abstraction | LIBRA's refactoring is a smaller span-based variant |
| Cao et al. (2023), babble, POPL | arXiv 2212.04596 | library learning modulo equational theories (e-graphs plus anti-unification) | It solves LIBRA's main failure (absorption, p_noise = 1.0). Behavioural fingerprints on probes are a cheap but **unsound** observational stand-in; I1's own failure mode 6 concedes this. |
| Grand et al. (2024), LILO, ICLR | arXiv 2310.19791 | LLM-guided synthesis plus Stitch compression plus auto-documentation | the neural-proposal variant of library learning already exists |
| Hewitt, Le & Tenenbaum (2020), Memoised Wake-Sleep, UAI | arXiv 2007.03132 | a memory of the best programs per task inside wake-sleep | this is LIBRA's frontier F and episodic cache |
| Minton (1990), utility of EBL, *AIJ* 42 | DOI 10.1016/0004-3702(90)90059-9 | the **utility problem**: learned control knowledge slows problem solving unless filtered by measured utility | **H-I1-2 ("accessibility forgetting") is the utility problem renamed.** Register it as a replication, not a new hypothesis. |
| Tambe, Newell & Rosenbloom (1990), expensive chunks, *Mach. Learn.* 5 | DOI 10.1007/BF00117107 | learned chunks raise match cost; fixed by restricting expressiveness | same phenomenon as H-I1-2 |
| Iba (1989), macro-operator discovery, *Mach. Learn.* 3 | DOI 10.1007/BF00116836 | macros built from earlier macros, with static and dynamic filters, learned during problem solving | the hierarchical macro cache plus filtering already exists |
| Johnson, Griffiths & Goldwater (2007), adaptor grammars; O'Donnell (2015), fragment grammars | cited by I1 (*unchecked* here) | a cache of whole derivations with mass proportional to reuse | the `libra_c` cache prior is this |
| Xu, Zhao, Song, Stewart & Ermon (2020), V-information, ICLR | arXiv 2002.10689 | "computation can create usable information"; the data-processing inequality fails under computational constraints | PROPOSAL §0.3's compute-not-information argument is this result, uncited |
| Wang et al. (2023), Voyager | arXiv 2305.16291 | a frozen LLM plus a skill library of verified programs, with no fine-tuning | the memory baseline that LIBRA's cache *is* |
| ARC: Chollet (2019); Alford et al. (2021); Butt et al. (2024), CodeIt | arXiv 1911.01547; 2110.11536; 2402.04858 | ARC as the benchmark; DreamCoder abstraction on ARC with bidirectional search; a neural model trained on its own solved programs with hindsight relabeling | CodeIt is the neural transfer LIBRA lacks (stored solutions → weights) |
| EGG neighbours: Rusu et al. (2016), progressive nets; Veniat, Denoyer & Ranzato (2021); Mendez & Eaton (2021); Fahlman & Lebiere (1990), cascade-correlation | arXiv 1606.04671; 2012.12631; 2007.07732; cascade-correlation *unchecked* | frozen columns; reuse-or-create modules under a task-driven prior; lifelong compositional modules; residual-correlation growth | EGG = these plus an evidence gate plus an optional interchange-intervention gate |

**Prior-art verdict.** No "already done" veto applies (the permissive rule). The verifiable delta, in one sentence:

> An online learner with two storage channels (MDL-gated abstractions refactored modulo probe fingerprints, plus a
> reuse-weighted whole-program cache), evaluated against a frozen searcher with perfect raw memory at matched
> per-decision compute.

My ablation shows that the first channel adds +0.06 at depth 3. The remaining delta is therefore "an OOPS macro
store weighted like an adaptor grammar". That is thin.

---

## 3. Validity audit

### 3.1 Baselines and compute accounting: not fair in five places

1. **Raw memory may not memoise; the learner may.**
   - `rawmem_solve` re-derives every retrieved past task from scratch at every decision.
   - It is never allowed to keep its own past answers. With those kept, it would be the `macro` / skill-library
     baseline.
   - It also re-solves a shared component twice when two components share an L1 concept (there is no memo within
     a decision).
   - This is the definition that decides the comparison (§4).
2. **The retrieval breadth was set once and untuned.**
   - Main runs use `--m_ret 2` (`run_batch.sh`): the 2 most recent instances per component, applied recursively.
     A depth-3 decision therefore launches 4 L2 re-solves, 16-24 L1 re-solves and the final search: 21-29
     searches inside one 50k cap.
   - Setting `m_ret 1` moves rawmem_eq at L3 from **0.20 to 0.36** (paired +0.16, range [−0.06, +0.63];
     retention L3 0.25 → 0.40).
   - It does, however, lower L2 (0.67 → 0.54), so no single m dominates. The fair baseline is adaptive breadth
     (iterative deepening m = 1, 2, 4).
   - The learner, by contrast, was iterated after a failed dev run on seed 0 (FAILED #2), which is also an
     evaluation seed.
3. **Offline compute goes only to learners.**
   - Learners get DreamCoder-style retries: libra_c spends 871k primitive applications offline, which is 61 % of its
     counted lifetime compute. Raw-memory arms get none.
   - Uncounted entirely:
     - sleep-time refactoring (fingerprint executions, segmentation dynamic programs, candidate scoring);
     - the learners' post-first-solution frontier search (`max_sols=5`, `slack=4` bits). `decision_compute`
       records only `first`; rawmem uses `max_sols=1`.
4. **The ~15× figure is per decision; over the lifetime it is ~2×, and LIBRA uses more than rawmem_eq** (table
   below).
5. **The non-oracle baseline is a strawman.**
   - `rawsim` retrieves with a fixed hand-made pixel-statistics embedding, with one setting (k = 4, depth 2), and
     first spends half the cap on a direct frozen search.
   - In a curriculum stream, plain *recency* retrieval would be near-oracle: the previous phase holds every
     component of the current one. Recency was not tried.

**Compute recount** (`recompute.py`; sources `I1/results/main/curriculum_p0.5_s*_B50000.json`):

| arm | L3 median per decision | L3 mean per decision | L3 solved-only median | lifetime online + offline | wall s per stream (incl. sleep for learners) |
|---|---|---|---|---|---|
| libra_c | 6,748 | 16,147 | 3,504 | 0.56M + 0.87M = **1.43M** | 10.8 [4.0, 3.8, 13.3, 13.7, 19.3] |
| rawmem_eq (oracle, cap B) | 50,000 (= cap) | 47,112 | 46,468 | **1.33M** | 6.6 |
| rawmem_inf (oracle, uncapped) | 98,182 | 127,800 | 62,530 | **2.75M** | 13.8 [2.2, 3.5, 30.5, 8.4, 24.3] |

How the ratios move:
- The per-decision median ratio, 14.6×, reproduces I1's "~15×".
- The mean ratio is 7.9×.
- The lifetime ratio is 1.9×.
- In wall-clock, libra_c is *slower* than oracle raw memory on 3 of 5 seeds (seeds 0, 1, 3). The CPU is shared,
  so wall-clock is noisy.
- At lifetime level, rawmem_eq used ~7 % *less* compute than libra_c.

### 3.2 Do the primitives match the generator? Yes, exactly, and so does more than the primitives

- **Primitives.** The learner's 16 tokens are the generator's 16 operations.
- **Composition.** Concatenation is the only generator operator and the only program form the learner has.
- **Candidate lengths match generator arities.** Fragment lengths (2, 3, 4) tokens cover the generator's
  arities: L1 = 3 primitives, L2 = 2-3 L1, L3 = 2 L2, plus 1 nuisance.
- **Level spacing matches the search reach.** Concepts are rejected if they equal any program of ≤ 2 primitives
  (L1) or ≤ 3 primitives (L2/L3). Each level is therefore placed just beyond the reach of the previous library
  (about 4-5 tokens at B = 5·10⁴).
- I1 states the mismatch is untested (RESULTS §8). Yet the headline numbers in PROPOSAL §3 appear without that
  qualifier.

### 3.3 Is the curriculum privileged information? Yes

- **What the curriculum encodes.** The stream is sorted by level. Each concept is shown 4 times. Every component
  appears in an earlier phase than its composites. Together these carry the generator's decomposition, which is
  exactly what a learner would have to discover.
- **No curriculum.** Everything fails: libra_c L2 0.13 / L3 0.08; frozen 0.08 / 0.00.
- **Shuffled order.** libra_c L3 falls to 0.38.
- **The oracle baseline is privileged in a different way.** It is told the hidden component identities. So
  "learner with curriculum vs raw memory with oracle" compares two different privileges.

### 3.4 Are the "novel" combinations novel? Only as new pairings of stored tokens

(`novelty.py`, which regenerates I1's worlds.)
- **Sample size.** There are only **13** L3-novel probes over 5 seeds, not 15 (seed 2 produced 1). The headline
  "0.93" is 12/13 probes.
- **Reversals.** 2/13 are the reverse order of a seen L3 pair.
- **Familiar components.** 13/13 combine L2 concepts that were streamed (and therefore cached). Every one shares
  at least one component with a seen L3 concept.
- **L2-novel triples.** 7/20 contain a complete seen L2 concept as a contiguous sub-span, so they are two-token
  problems for a cache.
- **What the probes test.** The probes are noise-free. Each is the generator's own operator (concatenation) applied
  to tokens the learner has stored. That tests systematic recombination of stored units under a built-in operator.
  No new structure is involved.
- The abstraction-vs-cache difference on novel L3 (+0.20) is 3 probes.

### 3.5 Recomputed load-bearing numbers

All reproduce. Their interpretation does not.

| number in I1 | recomputed | source / script | note |
|---|---|---|---|
| L3 stream: libra_c 0.78 vs rawmem_eq 0.20 | **0.775** [0.62, 1.00, 0.81, 0.50, 0.94] vs **0.200** [0.31, 0.62, 0.00, 0.06, 0.00] | `recompute.py` §1 | with m_ret 1: 0.36 |
| libra_c vs rawmem_inf (oracle, uncapped) at L3 | 0.775 vs 0.650. libra_c is better on seeds 1 and 2, worse on 0 and 3, tied on 4 | §1 | the mean gap is driven by seed 2 (+0.69) |
| "~15× cheaper" | 14.6× per-decision median; 1.9× lifetime; slower in wall-clock on 3/5 seeds | §3-4 | sleep and frontier compute uncounted |
| "11.8 vs 60.8 bits" | 11.8 vs 60.8. The mean is **2.00 tokens**: 21/62 solutions are 1 token (inlined length 7-20, i.e. a whole stored depth-3 answer), 26/62 are 2 tokens | §5 | the "compounding signature" is the code length of a retrieved answer |
| L3 solve by occurrence (1st → 4th) | libra_c 0.65 → 0.90; cache-only 0.65 → 0.75; rawmem_eq 0.15 → 0.25 (m_ret 1: 0.30 → 0.40); rawmem_inf 0.55 → 0.70 | §2, §8 | repetition supplies the last +0.25 of libra_c |

### 3.6 Vague or unfalsifiable statements, returned for sharpening

**On LIBRA:**
- **"Compounding" (§0.2).** Defined as growth of R_T(t) over a lifetime. It is never measured as a curve over t,
  only as solve rate per level. "Reach moved by two levels" is inferred from code lengths of *retrieved* answers.
- **"Relevance retrieval *is* the learning problem" (§0.3.3).** There is no test that could refute it.
- **"Causal abstraction" (§0.6).** For programs it holds by construction. For continuous units nothing is
  specified: no τ, no certification protocol, no run.
- **"Polynomial in lifetime" accessibility (§1.5).** This is a derivation for a count prior. D5 was not run; at 60
  tasks "no measurable age effect".
- **"LIBRA must win on compute, not necessarily on asymptotic solve rate" (D1).** Compute is undefined until sleep,
  frontier and fingerprint work are counted.

**On EGG:**
- Admission threshold, Bayes-factor τ, speed-prior γ and the candidate count are all unspecified.
- "Composition is feature reuse" means no compositional claim is made at all.
- The kill test (vs frozen random features + kNN) is sensible but unrun.

---

## 4. Simplest explanation of the 0.78 vs 0.20 depth-3 gap

**Memoisation versus recomputation under a hard cap. No abstraction or compounding is needed.**

1. **libra_c stores each solved program as one token.**
   - At depth 3 its solutions average 2.0 tokens.
   - A third are a single stored token whose inlined length is mostly 12-20: a complete earlier depth-3 answer.
   - Most of the rest are two stored tokens, which are typically two stored L2 answers concatenated.
2. **Delete the MDL abstraction channel and 0.71 remains.**
   - That is (0.713 − 0.200)/(0.775 − 0.200) ≈ **89 % of the gap**.
   - On first exposure to each depth-3 concept, the cache alone equals libra_c (0.65 each).
3. **rawmem_eq must rebuild, inside one 50k budget, everything libra_c has stored.**
   - That means 21-29 recursive searches at m = 2.
   - Its median L3 compute is exactly the cap, and its solved-only median is 46k. It is starved.
   - Its score depends on an untuned fan-out: 0.20 at m = 2, 0.36 at m = 1.
4. **Repetition does the rest.** Each L3 concept recurs 4 times. libra_c rises from 0.65 to 0.90 across
   occurrences because the earlier answer is stored.

Prediction, not yet tested: a frozen searcher given a skill library of its own verified past solutions would close
most of the gap. `cacheonly` is that system plus a count prior over primitives; the pure version is objection 2's
experiment.

---

## 5. Ranked objections and the cheapest resolving experiment for each

1. **No representation learning; the DSL equals the generator** (kill argument).
   - *Experiment:* I1's own D4, made sharper.
     - Generate tasks from a different primitive basis. Example: object-level operations, or 2-argument boolean
       combinations of shifted copies.
     - Give LIBRA the current 16 primitives, then repeat with only {shifts, and/or/xor/not}.
     - Measure whether depth-3 solve rate and the bits-per-task drop survive.
   - Cost: ~30 CPU-min.
   - If the gain vanishes, LIBRA is a DSL-matching result.
2. **The headline mechanism is a skill-library cache, not MDL abstraction.** libra_c − cache-only = +0.06 at L3;
   +0.00 on first exposure.
   - *Experiment:* rerun my `ablate.py` cache-only arm on p_noise = 1.0, shuffled and flat, with ≥ 10 seeds.
   - Add a pure Voyager-style arm: stored verified solutions, a uniform prior over stored programs, no counts.
   - Cost: ~15 CPU-min.
   - Kill the abstraction claim (I1's own D3) if libra_c − cache-only ≤ noise on every stream.
3. **Unfair memory baseline** (no memoisation, fixed m = 2, no offline compute).
   - *Experiment:* a total-compute-matched comparison.
     - Count sleep, fingerprint and frontier primitive applications for learners.
     - Give rawmem the same lifetime budget, with adaptive breadth (m = 1 → 2 → 4) and recency retrieval.
     - Plot solve rate against lifetime compute.
   - Cost: ~15 CPU-min.
4. **Compute claim inflated by accounting** (per decision 14.6×, lifetime 1.9×, wall-clock ~1.3×).
   - *Experiment:* instrument `Fingerprinter.__call__`, `fit_corpus` and post-first search in a subclass, as in
     `ablate.py`, and report lifetime totals.
   - Cost: ~5 CPU-min.
5. **Curriculum carries the decomposition.**
   - *Experiment:* a stream that interleaves the curriculum with 50 % flat distractor tasks and Zipfian concept
     frequencies, and in a second condition withholds one L1 component from the stream.
   - Report L3 solve rate as a function of the distractor ratio.
   - Cost: ~10 CPU-min.
6. **"Novel" is recombination of stored tokens; n = 13.**
   - *Experiment:* ≥ 30 novel probes per seed, and novel *structure*:
     - interleavings such as L1a·L2b·L1a;
     - L2 concepts with one internal primitive substituted;
     - compositions crossing levels.
   - Report probe counts, not seed means.
   - Cost: ~5 CPU-min.
7. **Depth ≤ 3; the predicted growth of the gap with depth is untested** (I1 concedes this).
   - *Experiment:* depth 4-5 worlds, solve rate vs compute curves, against the arms in objection 3.
   - Cost: ~30 CPU-min.
8. **Span-based abstraction fails under absorption** (p_noise = 1.0: L3 0.15). Real data is mostly
   context-modulated.
   - *Experiment:* single-hole templates (abstractions with one free slot) before any e-graph work.
   - Cost: ~20 CPU-min.
9. **Small n and a design tuned on an evaluation seed.**
   - The numbers: 5 seeds, 16 L3 tasks per seed, seed sd 0.19-0.34; libra_c vs rawmem_inf not separated.
   - *Experiment:* fresh seeds 5-14, with a pre-registered rule.
   - Cost: ~10 CPU-min.
10. **EGG has no evidence.**
    - *Experiment:* its own test 2.5.1 against frozen random features + kNN at matched active compute, on Team D's
      Tier-2 task.
    - Cost: ~30 CPU-min.

---

## 6. Could LIBRA's mechanisms transfer to neural architectures? How?

The compute-not-information framing transfers immediately, because it concerns evaluation, not architecture. It
is V-information's point (arXiv 2002.10689): computation creates usable information. Consolidating experience
into weights can only beat a frozen model with perfect retrieval in two ways:
- by saving inference compute;
- by making reachable, within a fixed budget, compositions that retrieval cannot compute.

So every DNI "learning beats memory" claim should report solve rate against *total* compute (including
consolidation) and against compositional depth. That is the most useful thing in I1's work.

MDL-gated immutable abstractions have a concrete neural form:
- Admit a new frozen module (adapter, expert or residual unit) only if its prequential code-length gain on
  held-out stream data exceeds log2(#candidates) bits. Prequential code length for networks:
  Blier & Ollivier, arXiv 1802.07044.
- Freeze each admitted module together with its input closure.

This is Veniat et al.'s reuse-or-create module search (arXiv 2012.12631) with an MDL gate in place of a validation
heuristic. It is testable on Tier 2. The risk: neural "parameter bits" are only defined prequentially or by
bits-back, and the gate may admit almost nothing at realistic data sizes, as `libra` admitted only about 7 entries
here.

The reuse-weighted prior has a neural form too:
- Use a router prior over frozen modules proportional to observed reuse (CRP-like).
- Add a floor routed to the "birth" path. This is OOPS's half-time split, applied as a routing floor.
- Measure accessibility forgetting as the compute or adaptation steps needed to re-identify an old module.

Finally, the step from cache to weights is CodeIt (arXiv 2402.04858): train the network on its own verified
solutions. That is the neural experiment LIBRA's unimplemented q_φ stands for.

None of these transfers is supported by anything in I1's toy.

---

## 7. Files, runs and trace

| file | what it is |
|---|---|
| `PROMPT.md` | verbatim critic brief (PROTOCOLS §E.5) |
| `recompute.py` → `recompute_output.txt` | recomputation from I1's JSONs |
| `novelty.py` → `novelty_output.txt` | novelty audit |
| `ablate.py` → `results/curriculum_p0.5_s{0-4}_B50000.json`, `logs/ablate_s*_p0.5.log` | the two ablations |
| `compare_ablation.py` → `compare_ablation_output.txt` | paired comparison with I1's runs, plus a determinism check: rawmem_eq L1 records are identical to I1's in 5/5 seeds |

**Runs for LOG import by the coordinator** (I did not write to `dni/lab/LOG.jsonl`; my brief restricts writes to
this folder):

| run | hypothesis | change | decision | reason |
|---|---|---|---|---|
| `K-I1-cacheonly-p0.5-s0..4` | H-I1-1 (abstraction vs cache) | `compress()` disabled | **keep (objection)** | L3 0.71 vs 0.78; first-exposure equal |
| `K-I1-rawmem-m1-p0.5-s0..4` | H-I1-1 (baseline fairness) | rawmem m_ret 2 → 1 | **iterate** | L3 0.20 → 0.36 but L2 0.67 → 0.54; needs adaptive m |

**My own failed expectation (for FAILED_IDEAS):** I expected m_ret = 1 to dominate m_ret = 2 for the capped
oracle baseline. It does not: it helps L3 and hurts L2. Lesson: the baseline's retrieval breadth must be adaptive,
not just smaller.
