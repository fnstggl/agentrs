# CAM Reuse — results (living document; every number links to its run directory under `$CAM_REUSE_HOME/experiments`)

## Summary (2026-11-30, first day)

1. **Baseline reset.** Frozen Ornith-1.5-9B acting in CAM Live's native tool-call format with its own episode
   history achieves 15 / 32 train-feature objectives on first attempt vs 1 / 32 for CAM Live's LC learner (same
   worlds, budget, metric; p 0.016). CAM Live's learner used Ornith only as a history-free prior. Every CAM Reuse
   learner is measured against frozen Ornith-in-context (R1).
2. **Experience contains transferable, world-specific knowledge.** Ornith with the verbatim records of its earlier
   attempts in a world solves 52 / 64 *unfamiliar* objectives there vs 36 / 64 without (return +0.09, p 0.008); another
   world's records do not help (12 / 32; own - other +0.44, p 0.008). Grounded mechanism facts extracted from the
   records are better still (29 / 32, return +0.16 vs frozen, p 0.039) (R2).
3. **OEL's extraction loses it, and consolidating OEL's lessons hurts.** OEL (LMOps textgame v4) lessons in context:
   12 / 32; consolidated into LoRA (weights only): 10 / 32, -0.22 vs frozen (3 seeds), p 0.023. SDPO consolidation
   likewise -0.25, p 0.031. Raw-record consolidation (OPCD-style, 30 steps, with or without practice contexts):
   neutral. OEL's default top-k KL has a degenerate negative optimum (fixed with a tail bucket) (R2, R2b-R2e).
4. **Persistent neural knowledge that improves decisions on unfamiliar objectives.** Consolidating grounded
   mechanism facts into LoRA (facts as the teacher context, train-feature + self-posed practice contexts, tail-bucket
   reverse KL, 120 steps) gives, with **no experience in context**, 25 / 32 held-out objectives vs frozen 51 / 96:
   achieved +0.25 [+0.12, +0.41] p 0.016, return +0.17 [+0.11, +0.25] p 0.008 over 8 worlds; the recipe was fixed
   before worlds 4-7 were run and holds there (14 / 16, return +0.22, all 4 worlds positive). It approaches the
   in-context memory (29 / 32) (R2f, R2g).
5. **The full cycle works within a lifetime** — with grounded memory in context (50 / 64 vs frozen 30 / 64, R4) and,
   with no memory in context, with repeated consolidation into the same adapter: objectives 2-7 33 / 48 vs frozen
   21 / 48 (return +0.16 p 0.008), the gap over frozen growing every cycle (+0.10, +0.17, +0.21); retention of early
   objectives partial (return +0.11, achievement = frozen); invalid calls rise in later cycles (R6).
6. **No measurable forgetting outside ServiceLab** for any consolidated adapter, including four consolidation cycles
   (exact-answer tasks and an unrelated tool unchanged; drift 0.005-0.04 nats/token) (R5, R6). Weights and the same
   facts in context do not add (R2h).
7. **The numerical core (ARROW, DreamerV3 lineage) does not learn transferable competence at this scale.** 200k
   simulated steps over 256 worlds: unseen worlds at random level (2 / 64 vs 0 / 64); with Ornith's experience as an
   observational buffer + BC: 13 % in training worlds, random on unseen worlds. Fixed along the way: reward
   hallucination (ARROW's MSE reward head -> DreamerV3 twohot) (R3).

8. **Strategic RL beats frozen Ornith across task families (2026-12-01).** One LoRA trained by GRPO (Agent
   Lightning / verl, vendored) on its own verified outcomes in three families improves unseen test instances of all
   three: return +0.146 [+0.103, +0.188] p 0.000, achieved +0.160 p 0.002 (mech +0.27, servicelab +0.08, workshop
   +0.09), no forgetting outside them. Cost: in servicelab it retries failed installs with nothing changed in
   between (0.90 per episode vs 0.02 for frozen Ornith) (R8).

9. **Learned numerical knowledge on Ornith's own states improves decisions, modestly (2026-12-01).** A small head on
   frozen Ornith hidden states predicts the immediate verified consequence of a candidate action on unseen instances
   (failure class 0.88 vs 0.76 from the clock) but not long-horizon value better than the clock; choosing among 4
   sampled calls by it beats ordinary sampling (+0.045 return, p 0.027) and Ornith's own most likely call (+0.071,
   p 0.000) (R10). It does **not** add to the RL adapter: over the RL policy's samples, value - first = +0.002
   (p 0.95) (R10b).

10. **Strategy learned by RL transfers to a family never trained on and is kept through further learning, but does
    not speed up learning there (2026-12-01/02).** An adapter trained by RL only on servicelab + workshop beats frozen
    Ornith on unseen mech instances zero-shot (return +0.065, p 0.000; it submits and hypothesises more). Trained
    further on mech it gains as much as a fresh adapter trained identically - over three training seeds the
    pre-registered learning-rate difference is nil (D10 - D0 +0.007 [-0.026, +0.040], p 0.71; the first seed alone
    had shown -0.067) - so it stays ahead (exp10 - fresh10 +0.071, p 0.000) and keeps its servicelab + workshop skill
    completely (-0.002, p 0.87): one continually trained adapter holds all three families. Experience adds; it does
    not compound (R9, R9r).

11. **Continued consolidation keeps learning over 4 cycles; rejecting harmful updates is not needed, anchoring
    keeps the policy responsive (2026-12-02).** With replay of earlier contexts, accepting every update gives held-out
    return +0.191 over frozen (p 0.008) and retention +0.257; a validation gate (+0.144) and a KL anchor to the
    accepted adapter (+0.136) are not detectably different (-0.05, unresolved), but the anchor cuts environment-rule
    violations from 0.116 to 0.037 per valid action (frozen 0.026). A harmful cycle the gate would have rejected was
    recovered by the next cycle. Without replay, return and retention are the same (+0.149) but violations (0.176)
    and drift (0.064 nats/token) are highest: replay and, more so, the anchor keep the policy responsive (R7).

Environment for the R1-R6 comparisons: CAM Live's ServiceLab (`cam_live/scripts/lc_env.py`, unchanged), worlds
0-7 (LC's worlds), 20 decisions per objective, every objective from an empty installation and an empty episode
context, LC's measures (`cam_live.predict.lc.realised_return`, gamma 0.9) and statistics (`lc_report.boot_ci`,
`signflip_p`: per world the mean over objectives, then over worlds; cluster bootstrap 95 % CI; exact sign-flip p).
CAM Live's arms are LC's own records (branch `backup/cam-live`, imported read-only by `scripts/import_lc_records.py`).

## Deliverables (spec section 13) — status

| # | deliverable | status |
|---|---|---|
| 1 | evidence-grounded selection of upstream implementations | `UPSTREAM.md` (13 repos inspected, pinned, licensed; 4 vendored and executed) |
| 2 | functioning repository-first learner assembled from existing code | Path A (OEL / SDPO losses and prompts verbatim, Ornith + PEFT); Path B (ARROW world model / actor-critic / replay verbatim + adapter, Plan2Explore math) |
| 3 | common experience and persistent-learning interface | `src/cam_reuse/experience.py` (Step / Feedback / ExperienceStore, real-observational-imagined separation), CAM Live checkpoint format for Path B, PEFT adapters + experience provenance for Path A |
| 4 | direct comparison against current CAM and frozen Ornith | R1 (CAM Live LC records, world-paired), all Path A / B arms vs frozen Ornith |
| 5 | evidence whether acquired neural knowledge improves decisions | **yes, in ServiceLab (R2g)**: facts-consolidated LoRA, weights only, 25 / 32 vs frozen 51 / 96 on unfamiliar objectives (achieved +0.25 p 0.016, return +0.17 p 0.008, 8 worlds; held-back worlds 4-7 replicate); OEL / SDPO consolidation harmful, raw-record consolidation neutral |
| 6 | evidence whether acquired neural knowledge transfers across objectives | held-out features of the same world (all Path A arms); unseen worlds (Path B): no positive transfer of *weights* shown; *memory* transfers within a world (R2) and does not across worlds (control) |
| 7 | account of unproven capabilities | section "Unproven" below |
| 8 | reproducible configurations, checkpoints, records | `scripts/*.sh`, every run's `run.json` (code commit, configuration, seeds), experience stores, `final_report.sh` |
| 9 | durable off-instance backups | GitHub release assets `ckpt-camreuse-*`, index + restore checks on `backup/cam-reuse` |
| 10 | recommendation for the unified architecture | `CAM_REUSE.md` section 8 |

## R1. Frozen Ornith acting with its own episode history already outperforms CAM Live's learner (2026-11-30)

`experiments/pathA/frozen_all1` (Ornith-1.5-9B, frozen, CAM Live's native tool-call format, temperature 1.0, no
thinking; objectives = the 4 train features then the 4 held-out features, one pass) vs CAM Live LC
(`camlive_lc/v2_p1_L`, `v2xl_p1_L`: the full learning cycle, objectives 0-7 = the 4 train features twice).

| measure (8 worlds x 8 objectives) | frozen Ornith | CAM Live LC v2 L | CAM Live LC v2-xl L (first 8) |
|---|---:|---:|---:|
| objectives achieved | **30 / 64** | 5 / 64 | 5 / 64 |
| discounted verified return | **0.234** | 0.125 | 0.126 |
| chosen action makes progress (oracle) | **0.209** | 0.088 | 0.091 |

Paired by world: achievement +0.391 [+0.250, +0.562], p 0.008; return +0.110 [+0.050, +0.179], p 0.016.
Over all 24 objectives CAM Live LC v2-xl L reaches 26 / 192 (13.5 %; its last block 13 / 64), still below frozen
Ornith's first pass. Reading: CAM Live's LC agent used Ornith only through a *history-free* prior (its own records
were empty, LC.md §2) and its learned value could only tilt that prior; Ornith given the episode's own observations
is a far stronger policy than anything CAM Live's learner reached. Any CAM Reuse learner must therefore be measured
against frozen Ornith-in-context, not against CAM Live.
Caveat: the feature mix of objectives 0-7 differs (frozen: 4 train + 4 held-out; LC: train features twice); the
matched comparison on the train features only is in R1b below.

**R1b, matched** (objectives 0-3 = the four train features, first attempt in each world, both arms):

| measure (8 worlds x 4 objectives) | frozen Ornith | CAM Live LC v2 L | LC v2 NL (no updates) | LC v2-xl L, objectives 20-23 (after 20 objectives of learning) |
|---|---:|---:|---:|---:|
| objectives achieved | **15 / 32** | 1 / 32 | 0 / 32 | 8 / 32 |
| discounted verified return | 0.227 | 0.070 | 0.053 | **0.282** |
| chosen action makes progress | 0.213 | 0.059 | 0.042 | — |

frozen Ornith - LC v2 L: achievement +0.438 [+0.281, +0.562] p 0.016; return +0.158 [+0.113, +0.214] p 0.008.
CAM Live's learner does accumulate world knowledge: after 20 objectives in the same world its return (0.282) passes
frozen Ornith's first-attempt return, though it still achieves fewer objectives. The question for CAM Reuse is whether
experience can be added *on top of* Ornith-in-context.

**Where frozen Ornith's decisions go** (frozen_all1, 1097 decisions): 44 % inspections (it reads the documentation
of all eight components in most episodes, relevant or not), 26 % successful installs, 24 % incompatible-variant
failures, 4 % dependency failures, 2 % invalid calls. It also installs components the feature does not need (it
cannot know which two components a feature requires until an acceptance reading moves): in world 2 "file uploads"
it installed database, web server and message queue (none required) and ran out of budget one step short. All of
this is world-specific knowledge that recurs across objectives (compatible variants, prerequisites, which components
a feature needs) — exactly what experience should supply.

## R2. Path A — OEL consolidation into Ornith (in progress)

Cycle 1 (`experiments/pathA/cycle1`): OEL textgame-v4 extraction from frozen Ornith's 4 train-feature episodes per
world (8-10 items per world), consolidation into a fresh LoRA per world (r 16, 30 steps x 4 on-policy samples, lr
1e-4, top-256 reverse KL; 10-15 s per step, 19.1 GB peak on one 3090; KL/token 0.01-0.04, occasionally 0.26-0.34),
evaluation on the 4 held-out features of the same world.

**Cycle 1 result (held-out features, 8 worlds x 4 objectives; weights-only = no experience in context):**

| arm | achieved | return | chosen progress |
|---|---:|---:|---:|
| frozen Ornith (frozen_all1, objectives 4-7) | 15 / 32 | 0.241 | 0.204 |
| OEL experience in context (written memory) | 12 / 32 | 0.209 | 0.179 |
| OEL-consolidated LoRA, weights only | 10 / 32 | 0.194 | 0.169 |

LoRA - frozen: achievement -0.156 [-0.281, -0.031] p 0.125; return -0.047 [-0.120, +0.031]. memory - frozen:
-0.094 [-0.281, +0.094].

Frozen Ornith's own run-to-run sampling variance is large: a second frozen run (seed 11, `cycle1/eval_frozen`)
achieved 21 / 32 vs 15 / 32 (+0.188 [-0.062, +0.438], p 0.28). Against **both frozen runs pooled (36 / 64)**:

| arm (held-out features) | achieved | return | achievement vs frozen (paired by world) |
|---|---:|---:|---|
| frozen Ornith, 2 runs pooled | 36 / 64 | 0.254 | — |
| OEL experience in context | 12 / 32 | 0.209 | -0.188 [-0.328, -0.047], p 0.094 |
| OEL-consolidated LoRA (own world), weights only | 10 / 32 | 0.194 | **-0.250 [-0.359, -0.141], p 0.016** |
| OEL-consolidated LoRA of *another* world | 10 / 32 | 0.135 | own - other world: +0.000 achieved, +0.059 [-0.043, +0.167] return |

**OEL consolidation as specified (textgame v4 extraction, 30 steps, LoRA r16, lr 1e-4) significantly harms Ornith on
unfamiliar objectives**, and the own-world adapter is not better than another world's on achievement: what was
consolidated is not world-specific mechanism knowledge. LoRA arms also made more invalid calls (5-6 per objective
across 8 worlds vs 1-5 frozen). **Neither the extracted experience in context nor its consolidation improves Ornith on
unfamiliar objectives of the same world; consolidation is, if anything, slightly harmful.** Reading: OEL's textgame v4
prompt asks for "generally useful [lessons] rather than only applicable for the current map"; the items are mostly
generic advice Ornith already follows (inspect prerequisites, try other variants) plus some wrong specifics (audit
below), while the world facts that matter here (compatible variants, prerequisites, which components a feature
needs) are mostly dropped. The raw-trajectory arms test whether the useful knowledge is in the experience at all.

**Raw experience in context (the written-memory control with verbatim records; `cycle1/eval_memory_raw`):**

| arm (held-out features, 8 worlds) | achieved | return | chosen progress | decisions |
|---|---:|---:|---:|---:|
| frozen Ornith (2 runs pooled) | 36 / 64 | 0.254 | 0.219 | 16.6 |
| raw records of the world's 4 train-feature episodes in context | **27 / 32** | **0.354** | **0.283** | **14.4** |
| OEL-extracted experience in context | 12 / 32 | 0.209 | 0.179 | 18.2 |

memory_raw - frozen: achievement **+0.281 [+0.078, +0.453] p 0.047**, return **+0.100 [+0.063, +0.136] p 0.008**,
chosen progress +0.064 [+0.038, +0.090] p 0.008. memory_raw - memory_oel: achievement +0.469 [+0.219, +0.688]
p 0.023. **The experience does contain knowledge that makes Ornith markedly better on unfamiliar objectives of the
same world (84 % vs 56 %); OEL's generic extraction discards it** (and adds errors).

Replication and mechanism control (`eval_memory_raw_s12`, `eval_memory_raw_xworld`):

| arm (held-out features) | achieved | return | decisions |
|---|---:|---:|---:|
| own-world raw records in context, 2 seeds pooled | **52 / 64** | **0.346** | 14.6 |
| *another* world's raw records in context (world w gets world w+1's) | 12 / 32 | 0.210 | 17.7 |
| frozen, 2 seeds pooled | 36 / 64 | 0.254 | 16.6 |

own-world - frozen: achieved +0.250 [+0.031, +0.422] p 0.094, return +0.092 [+0.059, +0.130] p 0.008; own-world -
other-world: achieved **+0.438 [+0.328, +0.516] p 0.008**, return +0.136 p 0.008; other-world - frozen: -0.188
[-0.344, -0.047] p 0.078. **The benefit is world-specific mechanism knowledge** (another world's records mislead),
not generic demonstrations of how to act. The question for persistent
neural learning is therefore whether consolidation can move what the raw records provide into the weights.

**Grounded mechanism facts in context (CAM-original extraction, `scripts/extract_facts.py`; `eval_memory_facts`):**
the frozen model compresses each world's raw records into the facts they directly show ("- FACT: the cache component
installed successfully with variant memcached", "... documentation lists web server as a prerequisite"; 19-33 facts
per world, ~1/5 of the raw records' length; world 1's 24 facts checked by hand against the true mechanics: all
correct).

| arm (held-out features) | achieved | return | chosen progress | decisions |
|---|---:|---:|---:|---:|
| **mechanism facts in context** | **29 / 32** | **0.410** | **0.320** | **13.8** |
| raw records in context (2 seeds) | 52 / 64 | 0.346 | 0.279 | 14.6 |
| OEL lessons in context | 12 / 32 | 0.209 | 0.179 | 18.2 |
| frozen (2 seeds) | 36 / 64 | 0.254 | 0.219 | 16.6 |

facts - frozen: achieved +0.344 [+0.141, +0.531] p 0.062, return **+0.156 [+0.054, +0.252] p 0.039**, chosen
progress +0.101 p 0.031; facts - OEL lessons: +0.531 [+0.312, +0.719] p 0.016; raw - facts: -0.094 (n.s.).
**Grounded, mechanism-specific extraction is the best experiential memory found** — the opposite design choice to
OEL's "general, not map-specific" lessons.

**R2b. Raw-context consolidation (OPCD-style: same OEL objective, teacher context = the raw records; weights only;
`cycle1/adapters_raw`, `cycle1/eval_lora_raw`):** 30 steps x 4 on-policy samples, lr 1e-4, r 16. KL/token per world
first -> last batch: 0.04->0.13, 0.41->0.006, 0.09->0.09, 0.27->0.03, 0.04->0.0005, 0.21->0.04, 0.05->0.13,
0.18->0.07 (the raw-context teacher differs from the student 2-4x more than OEL's).

| arm (held-out features, 8 worlds) | achieved | return | chosen progress |
|---|---:|---:|---:|
| frozen Ornith (2 runs) | 36 / 64 | 0.254 | 0.219 |
| raw records in context | 27 / 32 | 0.354 | 0.283 |
| **raw records consolidated into LoRA, no records in context** | 18 / 32 | 0.268 | 0.201 |
| OEL lessons consolidated into LoRA | 10 / 32 | 0.194 | 0.169 |

lora_raw - frozen: +0.000 [-0.188, +0.172] achieved, +0.014 [-0.039, +0.062] return (n.s.); lora_raw - lora_oel:
+0.250 [+0.062, +0.438] p 0.094; memory_raw - lora_raw: +0.281 [+0.125, +0.438] p 0.031. **Consolidating the
grounded raw records does not damage the policy (unlike OEL's lessons) but, at this dose, moves none of the
in-context benefit into the weights.** Dose-response (120 steps, lr 2e-4, worlds 0-3): R2c.

**R2e. SDPO (lasgroup/SDPO loss and templates, verbatim; on-policy environment feedback; `sdpo1/`):** 20 steps x 2
contexts x 4 siblings per world, self-teacher (current weights) with SDPO's reprompt (successful sibling as
"Correct solution", the real environment response as "feedback from your unsuccessful earlier attempt"), JSD alpha
0.5 over top-100 + tail. 3-6 of 8 samples per step carried a teacher signal; JSD per token fell 4-25x (e.g. world 6:
0.0109 -> 0.0005). Held-out features, weights only: **9 / 32** vs frozen (3 seeds pooled, 51 / 96): **-0.250
[-0.375, -0.115] p 0.031**; one objective had 14 invalid calls across 8 worlds (formatting damage). With a third
frozen seed (s12: 15 / 32) the pooled frozen rate is 53 %: lora_raw +0.031 (n.s.), lora_oel -0.219 [-0.312, -0.115]
p 0.023.

**R2c. A hazard in OEL's default consolidation objective.** OEL's scripts use `kl_penalty(..., "full")` over the
student's top-k indices with `KL_RENORM_TOPK=False`. Over a subset of the vocabulary the sum
sum_k p_s (log p_s - log p_t) is not a divergence: it can be negative, and its minimiser sets the student's probability
on each top-k token to p_t / e, moving the rest of the mass to unconstrained tail tokens. The best-shot run (facts as
teacher context, 120 steps, lr 2e-4) converged there: KL/token crossed zero at step 64 and fell to -0.27 by step 120
(`adapters_raw_best120_INVALID_negKL`, quarantined, not evaluated). The 30-step lr-1e-4 runs above never went
negative (minimum >= 0 in all 16 adapters), so R2 / R2b are not affected. Fix: `--kl-mode tail` (SDPO's tail bucket
with alpha = 1: the reverse KL over the top-k plus one tail bucket, >= 0; checked against a direct computation).

**R2d. Broader consolidation contexts (self-posed practice objectives; `adapters_raw_practice`,
`eval_lora_raw_practice`):** the raw-record consolidation of R2b with 24 practice contexts per world added
(the initial state of "get <component> installed and healthy" for every component in the world's records, x3; no
new environment interaction). On practice contexts the teacher-student gap is much larger (KL/token 0.24-0.38 vs
0.01-0.09 on the train-feature contexts). Held-out features, weights only: **17 / 32** vs frozen 51 / 96 (+0.000
[-0.167, +0.167]); vs R2b -0.031 (n.s.); raw memory in context - practice LoRA: +0.281 [+0.125, +0.422] p 0.023.
**Widening the context distribution does not, at 30 steps, move the in-context knowledge into the weights.**

**R2f. Best-shot consolidation: grounded mechanism facts as the teacher context + train-feature and practice contexts
+ 120 steps at lr 2e-4 + tail-bucket reverse KL (`adapters_raw_best120tail`, `eval_lora_raw_best120tail`; worlds
0-3 first, replication on 4-7 below).** Weights only, no experience in context:

| arm (held-out features) | achieved | return | chosen progress |
|---|---:|---:|---:|
| frozen, worlds 0-3, 3 seeds | 25 / 48 | 0.236 | — |
| **best-shot LoRA, worlds 0-3** | **11 / 16** | **0.368** | 0.237 |
| raw-record LoRA (R2b), worlds 0-3 | 7 / 16 | 0.216 | — |
| mechanism facts *in context*, worlds 0-3 | 13 / 16 | 0.341 | — |

best - frozen: return **+0.132 [+0.056, +0.237]** (positive in all 4 worlds; the exact sign-flip p cannot go below
0.125 with 4 worlds), achieved +0.167 [+0.042, +0.333]; best - raw LoRA: return +0.152 [+0.069, +0.235]; facts in
context - best: return -0.027 [-0.104, +0.067]. **First evidence that experience can be turned into weights that
improve decisions on unfamiliar objectives, matching the in-context memory on return — on 4 worlds, so it needs
the replication (worlds 4-7) before it counts.**

Dose ablation (same recipe, **30 steps** at lr 2e-4; `eval_lora_raw_best30tail`, worlds 0-3): **13 / 16, return 0.447,
chosen progress 0.295, 13.8 decisions** — best30 - frozen: return **+0.211 [+0.126, +0.296]**, achieved +0.292
[+0.125, +0.542], all 4 worlds positive (sign-flip p 0.125, the minimum with 4 worlds); best30 - best120: return
+0.079 [+0.051, +0.107]. 30 steps are enough and better than 120 (longer training drifts); compared with R2d (raw
records as teacher, OEL's top-k KL, 30 steps: = frozen), what changed is the teacher context (grounded facts instead of
raw records) and the KL (tail bucket). Replications on worlds 4-7 (30 and 120 steps) below.

**R2g. Replication on worlds 4-7 and all 8 worlds (facts teacher + practice contexts + tail KL, 30 steps, lr 2e-4;
`eval_lora_raw_best30tail`, `eval_lora_raw_best30tail_w4-7`):**

| arm (held-out features, weights only unless noted) | achieved | return | chosen progress | decisions |
|---|---:|---:|---:|---:|
| frozen Ornith (3 seeds) | 51 / 96 | 0.237 | 0.206 | 17.0 |
| **facts-consolidated LoRA, 8 worlds** | **23 / 32** | **0.402** | **0.281** | **14.5** |
| facts-consolidated LoRA, worlds 4-7 only (replication) | 10 / 16 | 0.357 | 0.267 | 15.3 |
| mechanism facts *in context* (not weights) | 29 / 32 | 0.410 | 0.320 | 13.8 |
| raw-record LoRA (R2b) | 18 / 32 | 0.268 | 0.201 | 17.1 |
| OEL-lesson LoRA (R2) | 10 / 32 | 0.194 | 0.169 | 17.9 |

8 worlds: LoRA - frozen return **+0.166 [+0.080, +0.242] p 0.016**, chosen progress **+0.075 [+0.028, +0.123] p
0.039**, achieved +0.188 [+0.021, +0.365] p 0.109; facts in context - LoRA: return +0.008 [-0.106, +0.120] (n.s.),
achieved +0.188 (p 0.25); LoRA - OEL LoRA: achieved +0.406 p 0.039, return +0.208 p 0.008. Worlds 4-7 alone:
return +0.120 [-0.008, +0.229], achieved +0.083 [-0.125, +0.292] (4 worlds; same direction, not significant on its
own). Caveat: the 30-step dose was chosen after seeing worlds 0-3 (R2f), so worlds 4-7 are the clean replication;
the 8-world statistic includes the selection worlds.

**Pre-specified replication (120 steps, the best-shot recipe fixed before worlds 4-7 were run;
`eval_lora_raw_best120tail_w4-7`):** worlds 4-7: **14 / 16, return 0.453**, chosen progress 0.331, 12.8 decisions;
vs frozen: return +0.216 [+0.156, +0.310], achieved +0.333 [+0.125, +0.542], all 4 worlds positive (p 0.125, the
4-world minimum). **All 8 worlds, 120 steps: 25 / 32 vs frozen 51 / 96 — achieved +0.250 [+0.115, +0.406] p 0.016,
return +0.174 [+0.110, +0.246] p 0.008, chosen progress +0.078 [+0.031, +0.138] p 0.008.** The 30-step variant (8
worlds: return +0.166 p 0.016) and the 120-step variant agree; the 120-step result on the held-back worlds is the
clean test and it holds.

**Reading: weights alone, with no experience in context, improve decisions on objectives the agent has never seen
in that world — the consolidated knowledge reaches the in-context memory's return though not yet its achievement
rate.** What made the difference relative to the failed routes: (1) the teacher context is grounded mechanism facts,
not LLM lessons or one-step self-feedback; (2) self-posed practice contexts exercise those facts outside the visited
states; (3) a proper (tail-bucket) KL. Not yet separated: the contribution of each of the three.

**R2h. Do consolidated weights and in-context facts add? (`eval_lora_memory_facts120`, mode `lora_memory`)** The
facts-consolidated adapters (120 steps, all 8 worlds) *with* the same facts in context: 23 / 32, return 0.427, chosen
progress 0.333, 13.3 decisions; vs facts in context alone (29 / 32, 0.410): achieved -0.188 [-0.312, -0.094] p 0.062,
return +0.017 (n.s.); vs the adapters alone (25 / 32, 0.411): n.s.; vs frozen: return +0.190 [+0.101, +0.284] p 0.008.
**They do not add**: the adapter encodes the same facts the context supplies, so either source alone gives the same
return, and the combination is, if anything, worse on achievement (13 invalid calls on one objective). (CAM Live's
LCL weights do add to records in world 0 — a different mechanism: a learned value / reranker, not consolidated
facts; `cam_live/docs/LCL.md` on feat/cam-live.) Consequence for the architecture: consolidation is a way to carry
knowledge *without* the context (when it no longer fits, or across restarts without retrieval), not a way to
stack more knowledge on top of the same memory.

**Consolidation scorecard (held-out features, weights only, vs frozen):** OEL lessons -0.22 (p 0.023), SDPO -0.25
(p 0.031), raw records (OPCD-style) +0.03 (n.s.). The two objectives whose teachers carry *less grounded* signal
(generic lessons; one-step self-feedback) damage the policy; distilling the grounded records is neutral.

Grounding audit of the extracted knowledge (world 1, by hand against the world's true mechanics; evaluation only):
of the world-specific claims, "database and cache require the web server" is correct; "auth service requires
cache, database and message queue" adds a wrong prerequisite (database); the account of what "user login" still
needed is wrong (it names object storage as an auth-service dependency); about half the 10 items are near-duplicate
general advice. Extracted reflections are not reliable facts — hence the raw-trajectory and grounded arms.

## R3. Path B — ARROW numerical core (in progress)

Development findings so far:
* Single-lifetime ARROW (one world, 12 objectives, 240 decisions; `experiments/dev`, `dev2`): no objective achieved
  in any variant (pure, world-model warm-up, Plan2Explore 0.1 / 1.0). The policy collapsed onto non-progress actions
  in the pure variant (mass on progress actions 0.03 -> 0.00) — 240 decisions are two to three orders of magnitude
  less experience than Dreamer-family learners use.
* Multi-world training (64 parallel worlds out of 256 training worlds, train features only): with ARROW's MSE reward
  head the imagined lambda-return rose to 1.46, above the maximum achievable return of 1.0, while real achievement fell
  below random (0.6 %): the actor exploited reward hallucinated on imagined states. DreamerV3's twohot reward head
  (zero-initialised output, C9) removes this (imagined return 0.13-0.15). Learning curves: R3a.
* Plan2Explore (intrinsic scale 0.1, twohot): achievement fell below random (1.0 % at 32k steps, return 0.08) —
  novelty-seeking pulls the policy away from installs; stopped.
* Representation is not the bottleneck: on all 232 documentation texts, a ridge probe decodes every
  "requires <component>" relation from the 128-d PCA of Ornith's embedding with held-out accuracy 1.00 (base 0.76),
  same as from the full 12288-d embedding (`RESULTS` probe, 10 random 2/3-1/3 splits per relation).
* Pure ARROW + twohot at 50k steps, lifetimes on unseen worlds 0-7 (all 8 features; in-lifetime learning on /
  frozen weights): 2 / 64 and 0 / 64 achieved, return 0.094 / 0.067 vs uniform 0 / 64, 0.066 — not different from
  random (`experiments/pathB/eval_th50k`). At 83k steps the training-world achievement is still at random level
  (3.4 %).
* Pure ARROW + twohot at 150k steps (2310 actor-critic updates; training-world achievement still 3.4 %), lifetimes
  on unseen worlds 0-7: learning 2 / 64, frozen weights 4 / 64, uniform 0 / 64; return 0.120 / 0.101 / 0.066;
  learning - uniform return +0.054 [-0.006, +0.114], p 0.156 (`eval_th150k`). Not established above random.
* ARROW + Ornith's observational experience (third buffer, BC 1.0, imagination actor-critic) at 50k steps, lifetimes
  on unseen worlds 8-15 (its Ornith data came from worlds 0-7): 3 / 64 vs uniform 2 / 64, return 0.083 vs 0.077
  (`eval_obs50k_w8-15`). In its training worlds it reaches 7.2 % achievement / return 0.246 at 90k steps (random
  ~3-5 % / ~0.19), and BC-only distillation of Ornith reaches NLL 0.91 but 4-6 % achievement in new worlds: 64
  episodes from 8 worlds teach world-specific choices, not Ornith's in-context strategy.
* Final 200k-step results on unseen worlds (lifetimes of 8 objectives, all features): pure ARROW + twohot (worlds
  0-7): 2 / 64 vs uniform 0 / 64, return +0.038 [-0.021, +0.108] p 0.46. ARROW + Ornith observational experience
  (worlds 8-15): 1 / 64 (in-lifetime learning) and 3 / 64 (frozen weights) vs uniform 2 / 64, return +0.009 /
  +0.012 (n.s.) — although it reached 13.2 % achievement / 0.322 return in its own training worlds at 198k steps.
  Split by feature: on the trained features of unseen worlds both variants have return 0.13-0.14 vs uniform 0.09
  but no more achievements; on unfamiliar features they equal uniform. What the numerical core learned is weak
  feature -> component association in familiar worlds, not a transferable way to discover a new world's mechanics
  within an episode. Its imagined lambda-return (2.1) again exceeded the achievable maximum (1.0): value estimates
  remain untrustworthy.
* For scale, frozen Ornith-in-context on the same unseen worlds 8-15 (all 8 features, `baselines/frozen_w8-15`):
  30 / 64 achieved, return 0.187 — vs the observational ARROW core 1 / 64, 0.086 (achieved +0.48 [+0.38, +0.60],
  p 0.008).
* Bug found and fixed in the first observational run: own experience was also written into the observational
  buffer (`FieldMulti.add`), so after ~60 chunks Ornith's episodes were overwritten and the BC term became empty
  (NaN); that run is kept as `mw_arrow_obs_th_BUG_overwritten` and rerun.

## Unproven (as of this document)

* **Generality of the consolidation result.** The facts-consolidation recipe beats frozen Ornith weights-only on
  unfamiliar objectives of the same world (single cycle: 8 worlds, p <= 0.016; four cycles: return p 0.008), but
  only in one environment family, and the recipe's three ingredients are not separated. R7 tested a per-cycle
  acceptance gate and a KL anchor to the previously accepted adapter over 4 cycles: all keep learning and retain,
  neither beats accepting every replayed update on held-out return, the anchor cuts rule violations by two-thirds;
  without replay return and retention are unchanged but violations and drift are highest.
* **Weights-only transfer across worlds or task families.** Not shown for any learner (Path B: random on unseen
  worlds; Path A cross-world adapters no better than own-world). R8's RL adapter transfers to unseen *instances* of
  the families it trained on; R9's servicelab + workshop adapter transfers zero-shot to mech (+0.065 return), a
  family it never trained on - one experience run, one unfamiliar family, small absolute effect.
* **Compounding (experienced CAM learns an unfamiliar family faster than fresh CAM).** Not shown. Over three training
  seeds (R9r) experience gives a head start that persists (+0.071 after 10 iterations) and full retention, but the
  same learning gain as a fresh adapter (D10 - D0 +0.007 [-0.026, +0.040]). Untested: more and more varied prior
  families, longer learning curves, unfamiliar families further from the experienced ones.
* **Long-horizon strategic value learning.** ARROW's imagined returns exceeded the achievable maximum (1.46, 2.1)
  in two configurations. R10's head on Ornith's states predicts immediate consequences well enough to choose among
  sampled actions of frozen Ornith (+0.045 return; nothing over the RL adapter, R10b), but its return-to-go
  predictions are no better than the clock's: no learned
  long-horizon value in this branch is trustworthy enough for planning or imagination.
* **Learned strategic intentions / hierarchical control (Director).** Not attempted: the core it would sit on has not
  learned.
* **Open-world (Discord / internet) operation.** Not attempted by CAM Reuse; the learner is not validated, and CAM
  Live's live deployment runs on the shared machine and bot.
* **Retention / plasticity over long lifetimes.** Measured over 4 consolidation cycles only (R6): plasticity
  maintained, retention partial; nothing beyond 8 objectives per world.
* **Generality beyond ServiceLab.** All controlled evidence is from one environment family (hidden prerequisite DAG
  and compatible variants); the contrast "grounded mechanism facts >> generic lessons" may not hold where useful
  knowledge is strategic rather than factual.

## R5. Forgetting outside ServiceLab (`scripts/capability_probe.py`, `experiments/probe/`)

Each consolidated adapter vs the base model (greedy, thinking off): 60 programmatic exact-answer tasks (2-digit
multiplication, alphabetical sorting, small word problems), 20 tool calls to an unrelated `get_weather(city)` tool,
and mean per-token KL(base || adapter) under teacher forcing on 27 held-out passages of CAM Live's documentation and
source (text no consolidation saw).

| adapter set (worlds 0-3) | exact-answer tasks (base 0.70) | unrelated tool calls valid (base 1.00) | KL drift on general text, nats/token (mean, range) |
|---|---:|---:|---|
| oel | 0.717 | 1.00 | 0.0051 (0.0033-0.0070) |
| sdpo | 0.712 | 1.00 | 0.0063 (0.0030-0.0106) |
| raw | 0.708 | 1.00 | 0.0065 (0.0042-0.0094) |
| raw_practice | 0.713 | 1.00 | 0.0074 (0.0036-0.0129) |
| facts30 | 0.696 | 1.00 | 0.0174 (0.0083-0.0313) |
| facts120 | 0.712 | 1.00 | 0.0382 (0.0247-0.0555) |

**No measurable loss of the probed capabilities from any consolidation route** (task accuracy within +-0.03 of base,
i.e. within noise for 60 items; every unrelated tool call valid). The adapters that changed ServiceLab behaviour
most (facts teacher) also move the model most on unrelated text — facts120 about 7x the drift of OEL — but drift
stays small (0.04 nats/token). OEL's and SDPO's harm in R2 is therefore task-specific (wrong ServiceLab decisions),
not general damage. Multi-cycle adapters: R6.

## R4. A lifetime with a growing grounded memory (`experiments/pathA/lifetime_facts`)

Ornith works through the 8 objectives of each world in sequence (4 train features, then the 4 held-out features;
worlds 0-7 in parallel); after every objective the world's raw records so far are compressed into mechanism facts
(the R2 fact extractor) and placed in context for the next objective. The memory (raw records + facts) is written
to disk after every objective (`memory.json`; the run is resumable). Compared with frozen Ornith on the identical
objective sequence (`frozen_all1`):

| objective | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lifetime (achieved of 8) | 4 | 7 | 5 | 7 | 7 | 5 | 7 | 8 |
| frozen (achieved of 8) | 4 | 5 | 0 | 6 | 5 | 4 | 3 | 3 |
| lifetime return | 0.204 | 0.485 | 0.371 | 0.439 | 0.427 | 0.439 | 0.395 | 0.528 |
| frozen return | 0.204 | 0.362 | 0.088 | 0.254 | 0.257 | 0.291 | 0.207 | 0.210 |

All 8 objectives: achieved 50 / 64 vs 30 / 64, **+0.312 [+0.094, +0.500] p 0.047**; return **+0.177 [+0.112,
+0.241] p 0.008**. Objectives 1-7 (after the first experience): +0.357, return +0.202 p 0.008. Objectives 4-7
(unfamiliar features): 27 / 32 vs 15 / 32, return +0.206 [+0.117, +0.298] p 0.008. (CAM Live LC v2-xl's learner:
13 / 64 in its last 8-objective block, after 24 objectives.) Objective 0 is identical by construction (no memory
yet), which is also a check that the two arms run the same harness. **The experience -> grounded knowledge ->
better decisions cycle works within a lifetime when the knowledge is kept in context.** Whether it persists in
weights is R2f.

## R6. A lifetime with repeated consolidation into weights (`experiments/pathA/lifetime_consolidate`)

Same worlds and objective sequence as R4 (4 train features, then the 4 held-out features), in blocks of 2 objectives.
Block 0 is acted on by frozen Ornith (no experience yet). After every block the world's records so far are compressed
into grounded facts and the world's LoRA **continues** training on them (R2g's recipe: facts as the teacher context,
all decision contexts so far + self-posed practice contexts, tail-bucket reverse KL, 30 steps at lr 2e-4 per cycle);
the next block is acted on by the new adapter with **no experience in context**. After the last block the final
adapters revisit the four train features (new seeds) to measure retention. `scripts/run_lifetime_consolidate.py`
(every step a separate, resumable process; worlds split over two GPUs).

| objective | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|
| weights-only lifetime (achieved of 8) | 3 | 7 | 7 | 4 | 6 | 6 |
| memory lifetime, R4 (facts in context) | 5 | 7 | 7 | 5 | 7 | 8 |
| frozen Ornith | 0 | 6 | 5 | 4 | 3 | 3 |

Objectives 2-7 (8 worlds): weights-only 33 / 48, return 0.380; memory 39 / 48, 0.433; frozen 21 / 48, 0.218.
**weights - frozen: return +0.162 [+0.100, +0.222] p 0.008, chosen progress +0.089 [+0.042, +0.139] p 0.008,
achieved +0.250 [+0.083, +0.417] p 0.062**; memory - weights: return +0.054 [-0.010, +0.120] (n.s.), achieved
+0.125 (n.s.).

**Plasticity across cycles.** Return of the weights-only lifetime by block (adapter after cycle 0 / 1 / 2): 0.273 /
0.446 / 0.420, vs frozen on the same objectives 0.171 / 0.274 / 0.209 — the gap over frozen grows with every cycle
(+0.10, +0.17, +0.21): later experience is still being learned into the same adapter.

**Retention.** The final adapters (after 4 cycles) on the first objectives (train features, new seeds): 16 / 32,
return 0.334 vs frozen's first attempt 15 / 32, 0.227 — return +0.106 [+0.021, +0.187] p 0.062, achieved +0.031
(n.s.). What was learned early is partly retained (return), but the final adapters are no better than frozen at
*completing* those first objectives, and below the memory lifetime there (23 / 32).

**Costs.** Invalid calls per block: 8 (frozen), 5, 21, 17 — they rise in the later cycles as the continued adapter
drifts. One episode (world 5, cycle-1 adapter) shows the characteristic failure: the adapter installed the right
variant first (knowledge used) but skipped the documented prerequisite, read the resulting "dependency error" as a
variant problem, invented non-existent variants and ended in a degenerate repeated token — consolidated knowledge
made the policy less responsive to the environment's own error feedback.

Forgetting outside ServiceLab across cycles (R5's probe, worlds 0-3):

| adapter (worlds 0-3) | exact-answer tasks (base 0.70) | unrelated tool calls valid | KL drift, nats/token (mean, range) |
|---|---:|---:|---|
| after cycle 0 | 0.696 | 1.00 | 0.0171 (0.0055-0.0297) |
| after cycle 1 | 0.733 | 1.00 | 0.0275 (0.0172-0.0464) |
| after cycle 2 | 0.721 | 1.00 | 0.0420 (0.0270-0.0745) |
| after cycle 3 | 0.704 | 1.00 | 0.0414 (0.0243-0.0738) |

Drift on unrelated text grows over the first cycles and then levels off (0.017 -> 0.041 nats/token); exact-answer
accuracy and unrelated tool use are unchanged. **Within these four cycles there is no measurable capability loss
outside ServiceLab; inside it, drift shows up as more invalid calls and as incomplete retention of completion
ability.**

## R7. Gated multi-cycle consolidation: replay, rejecting harmful updates, anchoring to the accepted adapter (`experiments/pathA/gated`)

Pre-registration: `designs/R7_gated_consolidation.md` (before any result). R6's recipe (facts-teacher distillation into
one LoRA per world, 4 cycles) with per-world splits: 4 lifetime features (acted on, the only experience), 2 validation
features (the gate's only input), 2 held-out features (never used for any decision; primary outcome). Arms:
**replay_all** (R6 recipe: all earlier decision contexts + practice, accept every update), **replay_gate** (same, accept
a candidate only if its validation return >= the accepted adapter's), **anchor_all** (same contexts + reverse KL to the
previously accepted adapter on earlier contexts, beta 1, accept every update). Final accepted adapters evaluated on all
features x 3 replicates (`report_r7.md`); 8 worlds, paired by world.

| final adapter (after 4 cycles) | held-out return | vs frozen | retention (lifetime features) vs frozen | invalid / decision | violations / valid action | violation right after a failure | probe task acc. (base 0.70) |
|---|---:|---|---|---:|---:|---:|---:|
| frozen Ornith | 0.201 | | | 0.023 | 0.026 | 0.071 | 0.700 |
| replay_all | **0.392** | **+0.191 [+0.093, +0.281] p 0.008** | +0.257 p 0.008 | 0.027 | 0.116 | 0.143 | 0.754 |
| replay_gate | 0.345 | +0.144 [+0.069, +0.214] p 0.031 | +0.210 p 0.008 | 0.030 | 0.090 | 0.196 | 0.715 |
| anchor_all | 0.337 | +0.136 [+0.018, +0.223] p 0.055 | +0.226 p 0.016 | 0.028 | **0.037** | 0.138 | 0.756 |
| current_all (no replay; run 2026-12-04) | 0.350 | +0.149 [+0.054, +0.237] p 0.023 | +0.239 p 0.008 | 0.020 | 0.176 | 0.305 | 0.752 |

vs replay_all (held-out return): replay_gate -0.047 [-0.111, +0.040] p 0.29; anchor_all -0.055 [-0.147, +0.035]
p 0.31; current_all -0.042 [-0.159, +0.106] p 0.57 - all below the ~0.1 this design can detect, so unresolved.
Four-arm report: `report_r7_4arms.md`.

Held-out return of the accepted adapters by cycle 0 / 1 / 2 / 3: replay_all 0.238 / 0.181 / 0.376 / 0.357; replay_gate
0.259 / 0.257 / 0.332 / 0.328; anchor_all 0.238 / 0.285 / 0.310 / 0.355; current_all 0.238 / 0.267 / 0.249 / 0.374.

* **All three keep learning and retain what they learned over 4 cycles** (pre-registered "preserves continued
  learning": every held-out curve rises after cycle 1), with no loss outside ServiceLab (probe accuracy 0.72-0.76,
  tool calls valid 1.00, KL drift 0.034-0.037 nats/token). R6's rise in invalid calls does not recur in any arm
  (0.027-0.030 per decision vs frozen 0.023; the extraction cap fix applies to all arms, so this is not attributable
  to an arm).
* **Rejecting harmful updates did not beat accepting every replayed update.** replay_all's cycle-1 update was harmful
  (-0.057 vs the previous adapter on held-out features; violations 0.30 per valid action) and the gate would have
  rejected it in 7 of 8 worlds - but accepting it cost nothing in the end: the next cycle recovered (+0.195,
  p 0.008) and replay_all finished highest. The gate is conservative and noisy: it accepted 4 / 6 / 2 of 8 updates
  in cycles 1-3, and its validation-based decision agreed with the held-out sign in 20 of 32 world-cycles.
* **Anchoring to the accepted adapter is the only mechanism that keeps the policy responsive to environment rules:**
  violations (repeating an install already shown incompatible, retrying a dependency failure with nothing installed
  since, reinstalling) 0.037 per valid action vs 0.116 for replay_all (frozen 0.026), with the smoothest learning
  curve and a held-out return not detectably lower. By the pre-registered rule it does not "reduce drift" (that
  needs lower invalid-call *and* violation rates at cycles 2-3; its invalid calls are lower at cycle 3 only), but it
  cuts the feedback-responsiveness cost that R6 and R8 showed by two-thirds. No arm is as responsive right after a
  failure as frozen Ornith (0.14-0.20 vs 0.07).
* **What replay does (the no-replay control, current_all: only the current block's contexts, accept every update).**
  Not return or retention: without replay the adapters reach the same held-out return (+0.149 vs frozen; -0.042 vs
  replay_all, unresolved) and retain as well (+0.239 vs +0.257). What replay buys is staying close to the base policy
  and its responsiveness: without it, environment-rule violations rise to 0.176 per valid action (replay 0.116, anchor
  0.037, frozen 0.026), violations right after a failure to 0.305 (replay 0.143, frozen 0.071), KL drift on unrelated
  text nearly doubles (0.064 vs 0.034-0.037 nats/token), and the learning curve dips at cycle 2 (candidate violations
  0.31). Ordering on the feedback cost: no replay > replay > replay + gate > replay + anchor. Violation rates are
  descriptive (no CI).
* **Limits:** one adapter per world (not a single persistent adapter); 4 cycles; ServiceLab only; ~0.1 detectable
  difference in return.

## R8. Strategic RL: one adapter, three task families, unseen instances (`experiments/strategic_rl/r8`)

Pre-registration: `designs/R8_R9_strategic_rl.md` (written before any RL result; amendments from a 2-iteration smoke
test recorded there). One rank-16 LoRA on Ornith trained by GRPO with Agent Lightning's rollout-level advantage and
per-rollout-mean dual-clip PPO loss and verl's GRPO advantage (vendored verbatim, `third_party/`), fully on-policy,
no KL to the base. Reward = verified discounted return (gamma 0.9), no shaping. 25 iterations x 6 tasks (2 per family,
a fresh instance each, training seeds 10000-19999) x 8 rollouts = 1,200 episodes; rollouts by vLLM 0.26, updates by
transformers + PEFT on one GPU (~7.5 min per iteration). Checkpoint chosen on validation seeds 20000-20005
(it25: pooled validation return 0.196 -> 0.381); test seeds 30000-30023 used once, at the end.

Families: **servicelab** (CAM Live's hidden prerequisite DAG + compatible variants), **workshop** (CAM Live's HMX:
hidden Poisson yields / jam rates of 5 stations x 4 recipes; reach a target in 12 runs), **mech** (CAM Live's MECH:
a hidden f(x, y); measure / fit a hypothesised form / submit; R^2 >= 0.9 on held-out inputs within 14 actions).

Test instances (24 per family x 2 repetitions; paired by instance; cluster bootstrap 95 % CI; sign-flip p):

| arm | family | achieved | return | return vs frozen | achieved vs frozen |
|---|---|---:|---:|---|---|
| frozen | mech | 0.125 | 0.059 | | |
| rl25 | mech | 0.458 | 0.326 | **+0.267 [+0.206, +0.328] p 0.000** | +0.333 [+0.167, +0.521] p 0.004 |
| frozen | servicelab | 0.438 | 0.214 | | |
| rl25 | servicelab | 0.500 | 0.298 | +0.083 [+0.008, +0.156] p 0.040 | +0.062 (n.s.) |
| frozen | workshop | 0.333 | 0.334 | | |
| rl25 | workshop | 0.417 | 0.423 | +0.089 [+0.030, +0.145] p 0.008 | +0.083 (n.s.) |
| frozen | all | 0.299 | 0.202 | | |
| **rl25** | **all** | **0.458** | **0.349** | **+0.146 [+0.103, +0.188] p 0.000** | **+0.160 [+0.062, +0.257] p 0.002** |
| rl15 | all | 0.417 | 0.322 | +0.120 [+0.087, +0.153] p 0.000 | +0.118 [+0.042, +0.201] p 0.008 |

**One adapter trained by RL on its own verified outcomes beats frozen Ornith on unseen instances of all three
families** (return in every family; achievement pooled and on mech). Capability probe (R5): exact-answer tasks 0.717
vs base 0.700, unrelated tool calls valid 1.00, KL drift 0.0027 nats/token — no forgetting outside the families.

What changed in behaviour (test episodes, `eval_test/experience.sqlite`; per episode):

| family | measure | frozen | rl15 | rl25 |
|---|---|---:|---:|---:|
| mech | episodes that submit | 0.35 | 0.85 | 0.98 |
| mech | measurements before the first fit | 11.2 | 8.6 | 5.0 |
| mech | distinct hypothesised forms fitted | 1.35 | 1.67 | 2.08 |
| mech | achieved, given a submission | 0.35 | 0.34 | 0.47 |
| workshop | inspect actions | 1.48 | 0.19 | 0.29 |
| servicelab | inspect actions | 8.1 | 4.2 | 2.5 |
| servicelab | failed actions | 5.2 | 6.8 | 9.5 |
| servicelab | **stale repeats**: an exact call that already failed, retried with nothing successfully installed since | **0.02** | **0.23** | **0.90** |
| servicelab | the same, reset only by reward (the definition first reported here; over-counts, see below) | 0.35 | 0.92 | 2.27 |
| servicelab | retries of a variant already reported "incompatible with this environment" | 0.02 | 0.02 | 0.04 |

* **mech:** a strategy change, not only "submit more": it hypothesises earlier (first fit after 5 instead of 11
  measurements), tests more alternative forms, and its submissions succeed more often (0.47 vs 0.35).
* **workshop / servicelab:** the policy learned that information-gathering actions (inspect) rarely pay back under a
  discounted, budget-limited return, and acts sooner.
* **Cost - less responsive to environmental feedback in servicelab.** The RL adapter retries an exact install that
  already failed, with nothing successfully installed in between, 0.90 times per episode vs 0.02 for frozen Ornith
  (mostly "dependency error" installs retried before the missing prerequisite exists); it does not retry variants
  reported incompatible (0.04 vs 0.02). The return does not penalise a failed action beyond the time it costs, so
  trial-and-error installs beat inspecting. rl15 has the better servicelab return (+0.145) with fewer stale repeats
  (0.23). This is the same failure as R6's consolidated adapters (less responsive to error feedback), now produced by
  RL; the pre-registered reward was not changed after the fact.
* *Correction (2026-12-01, `scripts/behaviour_report.py`, `experiments/strategic_rl/r8/report_behaviour.md`):* the
  first version of this section reported 2.27 vs 0.35 ("6.5x") with a definition that reset only on positive reward
  and so also counted retries made after a prerequisite had been installed in between, which are legitimate. The
  stricter count above is the one to use; the direction is unchanged, the absolute size is smaller.

Caveats: one RL training seed; one backbone; three families whose mechanics are CAM Live's toy environments; the
budget display on workshop / mech observations was added before any result (frozen Ornith never submitted on mech
without it). R9 below tests whether the strategy transfers to a family never trained on and whether it speeds up learning
there.

## R9. Does RL experience transfer to an unfamiliar family, and does it make learning there faster? (`experiments/strategic_rl/r9`)

Pre-registration: `designs/R8_R9_strategic_rl.md` (R9 run specification, fixed before any R9 rollout). Same GRPO
recipe as R8. (1) Experience: 25 iterations on servicelab + workshop only (seed 0) -> `sw25`. (2) Learning mech, a
family neither arm has trained on: 10 iterations of 6 mech tasks x 8 rollouts with identical tasks (training seed 1),
from `sw25` (**exp**) or from a fresh LoRA (**fresh**). Test: mech seeds 30000-30023 x 4 repetitions; servicelab +
workshop seeds 30000-30023 x 2. Paired by instance; cluster bootstrap 95 % CI; sign-flip p.

**Experience stage (servicelab + workshop test instances):** sw25 vs frozen: servicelab +0.173 [+0.117, +0.226]
p 0.000, workshop +0.042 p 0.053, both +0.107 [+0.069, +0.146] p 0.000 (validation 0.287 -> 0.390). It does not show
R8's feedback cost: stale repeats 0.02 vs frozen 0.00 per episode (R8's rl25: 0.90).

**Mech test instances:**

| arm | mech iterations | return | achieved |
|---|---:|---:|---:|
| frozen | 0 | 0.037 | 0.104 |
| sw25 (experience only) | 0 | 0.102 | 0.219 |
| fresh5 / fresh10 | 5 / 10 | 0.117 / 0.129 | 0.198 / 0.219 |
| exp5 / exp10 | 5 / 10 | 0.070 / 0.127 | 0.125 / 0.219 |

| quantity (return) | estimate |
|---|---|
| D0 = sw25 - frozen (zero-shot head start) | **+0.065 [+0.038, +0.096] p 0.000** (achieved +0.115 p 0.027) |
| D5 - D0 (pre-registered learning-rate difference) | **-0.113 [-0.153, -0.073] p 0.000** |
| D10 - D0 | **-0.067 [-0.104, -0.028] p 0.003** |
| D10 = exp10 - fresh10 | -0.002 [-0.035, +0.032] p 0.90 |
| gain exp10 - sw25 / fresh10 - frozen | +0.025 (n.s.) / +0.092 p 0.000 |

* **Transfer to a family never trained on: yes, zero-shot.** RL on servicelab + workshop alone makes Ornith better on
  mech (+0.065 return). Behaviour (`report_behaviour.md`): it submits a formula in 0.60 of episodes vs 0.30 and
  fits 1.80 hypothesised forms vs 0.95 - the "act / hypothesise sooner under a budget" strategy carries across
  families. The first weights-only transfer across families in this branch.
* **Compounding, training seed 1 only (superseded by R9r below):** the experienced adapter gains less from the same
  mech training than the fresh one (pre-registered Dk - D0 < 0 at k = 5 and 10). At k = 5 it is *below* its own starting point (exp5 - sw25 = -0.032
  p 0.025; validation dips too); at k = 10 both arms are at the same level. The head start is not converted into
  faster learning.
* Not signal starvation: the experienced arm's training groups had as much within-group reward variance as the fresh
  arm's (share of all-equal groups 0.17 vs 0.23).
* **Retention: complete** (R9r, `report_retention.md`; servicelab + workshop test instances x 2). After 10 mech
  iterations the experienced adapter keeps its servicelab + workshop skill: exp10 0.370 vs sw25 0.373 return
  (-0.002 [-0.034, +0.024] p 0.87; servicelab -0.031, workshop +0.026, both n.s.), invalid calls 0.008 vs 0.011
  per decision. The fresh adapter trained only on mech is at frozen level there (0.254 vs frozen 0.266). So the
  continually trained adapter ends with both skills (mech 0.127 = fresh10's 0.129, servicelab + workshop +0.104 over
  frozen), where the specialist has only one: sequential RL on a new family did not overwrite the earlier ones over
  10 iterations - the property a single persistent learner needs.
* Caveat on the seed-1 analysis: the CIs cover test instances, not training runs - hence R9r.

**R9r: three training seeds (pre-registered decision rule; `report_compounding_3seeds.md`, `report_behaviour_all.md`).**
Mech stage repeated with training seeds 2 and 3, same experience adapter, same test instances (24 x 4 per arm):

| quantity (return; per training seed 1 / 2 / 3) | per seed | 3-seed mean, per instance | seeds > 0 |
|---|---|---|---|
| exp10 / fresh10 | 0.127 / 0.269 / 0.247 vs 0.129 / 0.153 / 0.146 | 0.214 vs 0.143 | |
| **D10 - D0** (pre-registered learning-rate difference) | -0.067 / +0.051 / +0.036 | **+0.007 [-0.026, +0.040] p 0.71** | 2/3 |
| D5 - D0 | -0.113 / -0.010 / +0.002 | -0.040 [-0.068, -0.013] p 0.010 | 1/3 |
| **D10 = exp10 - fresh10** (end point) | -0.002 / +0.116 / +0.101 | **+0.071 [+0.044, +0.099] p 0.000** | 2/3 |
| gain exp10 - sw25 / fresh10 - frozen | +0.025 / +0.167 / +0.145 vs +0.092 / +0.116 / +0.109 | +0.112 vs +0.106 | 3/3, 3/3 |
| exp10 - frozen | | +0.177 [+0.133, +0.223] p 0.000 (achieved +0.194 p 0.002) | |

* **Pre-registered verdict: no detectable difference in learning rate.** The three-seed D10 - D0 is +0.007 with a CI
  including 0. Experience neither speeds up nor slows down what 10 iterations of mech RL add (+0.112 vs +0.106).
  Seed 1's negative result (R9 above) was one training run; seeds 2 and 3 go the other way. Early (k = 5) the
  experienced arm gains somewhat less (-0.040, p 0.010; driven by seed 1).
* **The head start is kept, not used up:** after 10 mech iterations the experienced adapter is still ahead of the fresh
  one by about its zero-shot head start (D10 +0.071 vs D0 +0.065; achieved +0.049 p 0.07). With complete retention of
  servicelab + workshop (above), the continually trained adapter is better than the specialist on the new family *and*
  keeps the old ones. Experience adds; it does not compound.
* Behaviour, seeds 2-3: the experienced adapters hypothesise earlier (first fit after 5.1 / 4.5 measurements vs 6.4 /
  9.3 for fresh) and submit in 0.92 / 0.99 of episodes (fresh 0.95 / 0.69).
* Limits: one experience run (seed 0) and one unfamiliar family; 10 mech iterations; the "learning rate" is measured
  as gain over 5 and 10 iterations, not over a longer curve.
  R8's mech result (0.326 after 25 mixed iterations) is not comparable with fresh10 here (10 vs 25 updates).

## R10. Learned value on Ornith's own hidden states, used to choose actions (`experiments/predictive/r10`)

Pre-registration: `designs/R10_predictive_value.md`. Data: frozen Ornith on 200 fresh instances per family (seeds
12000-12199; 600 episodes, 8,664 decisions, every context stored). Features: frozen Ornith hidden states (layers 8, 16,
24, 32) at the last response token (state-action) or last prompt token (state). Labels, all verified: immediate
progress, failure class, return-to-go (gamma 0.9), eventual achievement. Head: LayerNorm-MLP 2 x 256, trained on 70 %
of instances, scored on the other 30 % (180 instances, 2,595 decisions, instance-disjoint).

**Prediction on unseen instances:**

| representation | progress AUC | failure-class acc. | return-to-go R^2 | achievement AUC |
|---|---:|---:|---:|---:|
| state-action, layer 8 | 0.919 | 0.879 | 0.166 | 0.708 |
| state-action, layer 24 | 0.907 | 0.881 | 0.210 | 0.685 |
| state-action, 4 layers | 0.872 | 0.884 | 0.143 | 0.691 |
| state-action, 4 layers, PCA-128 | 0.907 | 0.873 | 0.129 | 0.699 |
| state only, 4 layers | 0.870 | 0.803 | 0.105 | 0.724 |
| family + step fraction only | 0.888 | 0.761 | **0.359** | **0.785** |

* Ornith's state-action representation carries **action-conditioned knowledge of the immediate verified consequence**:
  failure class 0.88 vs 0.80 from the state alone and 0.76 from the clock; progress AUC up to 0.92.
* It does **not** give a better long-horizon value than the clock: return-to-go R^2 and achievement AUC are best for
  family + step fraction, and per-family return-to-go R^2 of every hidden-state head is negative (overfitting at 6k
  decisions). PCA-128 loses almost nothing for these heads, so Path B's failure was not mainly the 128-d budget.

**Deciding with it.** On 16 test instances per family (seeds 30000-30015), frozen Ornith samples 4 candidate calls at
every decision; a selector picks one. Verified outcomes, paired by instance:

| selector | return (all) | vs first sample | vs Ornith's most likely sample |
|---|---:|---|---|
| first sample (= ordinary sampling) | 0.196 | | |
| Ornith's most likely sample (log-prob) | 0.170 | -0.026 (n.s.) | |
| **value head** | **0.241** | **+0.045 [+0.008, +0.084] p 0.027** | **+0.071 [+0.038, +0.105] p 0.000** |

Per family vs first sample: servicelab +0.084 p 0.046, workshop +0.055 (n.s.), mech -0.004 (n.s.). The log-prob
selector is worst on mech (0 / 16 achieved: Ornith's most likely call is always another measurement). Achievement:
value 0.29 vs first 0.25 (n.s.). **The pre-registered inclusion criterion (beat both reference and log-prob selector on
test instances) is met; the effect is modest (one repetition, 48 instances) and about a third of R8's RL gain
(+0.146).** Because all candidates of a decision share the clock, the ranking comes from the action-conditioned part
of the prediction (the part the hidden states do better than the clock). Whether the two mechanisms add: R10b below.

**R10b: does value selection add to the RL policy? No** (pre-registered in `designs/R10_predictive_value.md`,
`experiments/predictive/r10b`). Acting policy: R8's RL adapter (it25); value head: R10's, unchanged. Same 16 test
instances per family, N = 4:

| arm | return (all) | achieved (all) | vs frozen first sample (R10) |
|---|---:|---:|---|
| frozen, first sample (R10) | 0.196 | 0.250 | |
| RL, first sample | 0.358 | 0.500 | +0.162 [+0.099, +0.223] p 0.000 |
| RL, value-head selection | 0.360 | 0.458 | +0.163 [+0.103, +0.223] p 0.000 |

Value - first with the RL policy: **+0.002 [-0.049, +0.052] p 0.95** (mech +0.026, servicelab +0.033, workshop
-0.054 p 0.13; workshop achieved 0.50 -> 0.25). **The pre-registered criterion ("add" only if value - first > 0 with
the RL policy) is not met.** RL alone reproduces R8's gain on these 48 instances (+0.162). The head was trained on
frozen Ornith's decisions only; whether it fails here because the RL policy's candidates are outside its training
distribution, or because RL already absorbed the immediate-consequence knowledge the head carries, is not separated
(the candidates' value scores were not stored). Status: the value head is useful over frozen Ornith only; the
deployable learner is the RL adapter.
