# The core commercial demonstration (DIRECTIVE Part 7 §15): "PolicyDesk-1k"

Team J, 2026-12-10. This is an implementation spec. Evidence for the design choices is in `BENCHMARK_AUDIT.md`;
measured costs are in §9.

## 0. The demonstration in five sentences

1. Two copies of SmolLM2-360M-Instruct (replicated on Qwen3-0.6B) serve the same seeded stream of 1,000 cases from
   **PolicyDesk**. PolicyDesk re-implements ServeLearnBench-Banking:
   - each world has a private hidden policy (9 rules, 3 of them documented with stale values, 5 undocumented);
   - the rules are introduced in three phases: card transactions, then transfers, then limit increases;
   - the agent gets only `correct` / `incorrect` verdicts, with at most 3 attempts per case.
2. One copy stays frozen and uses the best of four memory systems, selected on dev data with the same tuning budget
   as the learner:
   - BM25 retrieval of verified episodes;
   - hybrid dense retrieval;
   - symbolic notes induced from the episodes;
   - notes the model writes itself.

   The other copy runs our continual-learning architecture. Until a team delivers one, the placeholder is a
   fine-tune + replay reference.
3. After 0, 1, 5, 10, 20, 50, 100, 500 and 1,000 experiences, frozen copies of both are tested on tasks that never
   occur in the stream:
   - new instances (N1);
   - cross-phase compositions (multi-case tickets, ranked alternatives) (N2);
   - new task forms (threshold, counterfactual, constructive and re-serialised cases) (N3).

   Both are also tested on retention probes for documented behaviour and general capability. The learner is tested
   with retrieval off and on, and again after a kill-and-restore with its memory store deleted.
4. The controls rule out the three confounds:
   - **stored solutions**: a nearest-neighbour-copy baseline, an exact cache, and a store-deleted restart;
   - **privileged information**: the hidden policy lives only in a separate process; an audit of every byte the
     learner sees; a sentinel set of unlearnable items;
   - **a hand-coded planner**: a static audit that the learner has no domain parsing; a shared syntax-only
     constrained decoder;
   - **format or exposure effects**: wrong-policy, shuffled-verdict and no-feedback training controls.
5. The result is convincing if, at 1,000 experiences, the learner **with retrieval off** beats the best memory system
   by ≥ 10 points on N2 + N3 (and with retrieval on by ≥ 5), loses ≤ 1.5 points of general capability, and restarts
   bitwise. It falsifies the programme's premise at this scale if the weights demonstrably hold the knowledge (N1)
   but do not beat memory on N2 + N3, on both models.

## 1. What §15 requires, and how each requirement is measured

| §15 requirement | endpoint (primary in bold) | section |
|---|---|---|
| improved success on novel tasks | **success on N2 ∪ N3 (280 never-seen items per world) at 1,000 experiences, learner with retrieval off (P-off) vs the best memory system (R-best)** | §4, §10 |
| better sample efficiency | experiences to reach 50 % of the oracle-in-context ceiling on N2 ∪ N3; the crossover checkpoint against R-best | §8 |
| reliable preservation of previous capabilities | general-capability probes G; documented-behaviour items F; forgetting of phase-A knowledge (TA) | §4.5, §8 |
| persistent improvement after a restart | bitwise-identical predictions after SIGKILL → fresh process → load, with the memory store deleted | §6.4 |
| demonstrable benefit from learned weights | P-off vs its own reset (blind); P-off vs the wrong-policy, shuffled-verdict and no-feedback controls | §7.4 |
| competitive with or better than retrieval | P-off vs R-best and P-on vs R-best, reported separately | §10 |
| reasonable computational cost | CPU-seconds per verified success (inference only, and amortised over deployment volume); learning CPU per experience | §8.3, §9 |
| not explained by stored solutions, privileged information or a hand-coded planner | §7 controls, each with a mechanical check | §7 |

## 2. Models: what is feasible on CPU

| | SmolLM2-360M-Instruct (**primary**) | Qwen3-0.6B (**replication**) | Qwen3-1.7B (optional reader-scale check) |
|---|---|---|---|
| parameters | 361.8 M | 596.0 M | ~1.7 B |
| context length | 8,192 | 40,960 | 40,960 |
| cost relative to 360M (measured, §9) | 1× | 1.6-1.9× | not measured (~4-5× by size) |
| use | every arm | every arm, run in non-thinking mode (`enable_thinking=False`) | frozen R-best only, as a test of whether a bigger reader closes the gap (§13, R2) |

Both primary models are in the read-only shared cache and load offline. Qwen3-1.7B is also in the cache but is not
on the preamble's list of available models, so the coordinator must approve using it. Run everything in fp32 on one
thread per process, pinned to the team's CPUs.

**Why not one model.**
- 360M is cheap enough for 1,000-experience streams on several worlds.
- 0.6B tests whether the conclusion survives a stronger in-context reader. That matters because a weak reader
  handicaps memory systems (§13, R2).

## 3. Task family: PolicyDesk (a sealed-capable re-implementation of ServeLearnBench-Banking)

**Why a generator and not ServeLearnBench itself:**
- SLB's hidden policies are in its public repository;
- its test tasks are new instances only (N1);
- it has no never-seen task forms.

PolicyDesk keeps SLB's protocol: outcome-only scores, a manual that is partly wrong, Hidden vs Fully-Specified
cases, and rule-based grading. It adds private per-world policies, phased introduction, and generated N2 / N3 test
forms.

SLB itself runs alongside as the published anchor (§3.6).

### 3.1 The world

A world is fixed by a `world_seed`. Discovery uses dev seeds; confirmation uses sealed seeds derived by evalx (§11).
It contains:

**Accounts.** 400 accounts, `ACC-######`, each with:
- verification ∈ {basic, verified};
- standing ∈ {good, chargeback} (P(chargeback) = 0.1);
- tenure_years ∈ 0..15;
- current_limit ∈ {1,000, 1,500, …, 10,000}.

**Merchants.** 120 merchants, `MER-###`, each with a name, a category from 10 categories (groceries, utilities,
dining, fitness, electronics, travel, jewelry, gift_cards, pharmacy, software) and a region ∈ {domestic, overseas}.

**Payees.** 80 payees, `PAY-###`, each with a name and an age in days since it was added (0..400).

**Entity pools.** Each world splits every entity type into a **stream pool** (70 %) and a **test pool** (30 %).
Knowledge-bearing entities are the exception: the restricted payees (H4) are drawn from the stream pool and also
appear in tests, because knowing them *is* the knowledge.

**Case kinds:**

| kind | id | fields |
|---|---|---|
| card transaction | `TXN-######` | account, merchant, amount ∈ [5, 3,000] |
| outbound transfer | `TRF-######` | account, payee, amount ∈ [50, 20,000] |
| limit increase | `LIM-######` | account, requested limit ∈ [1,000, 20,000] |

### 3.2 The hidden policy and the visible manual

Each world draws one policy. Rules are checked in the documented precedence below, and the first rule that matches
decides the case. Parameters are drawn per world from the stated ranges. The categories c1, c2, c3 are distinct.

| id | kind | hidden condition | decision | what the visible manual says |
|---|---|---|---|---|
| D7 | LIM | standing = chargeback | `deny:account_standing` | stated correctly (documented) |
| H4 | TRF | payee ∈ S, \|S\| = 4 | `deny:restricted_payee` | "screened against a compliance roster; entries are not published" |
| H3 | TXN | category = c3 ∧ merchant region = overseas | `deny:corridor_blocked` | "no category is restricted by region" (wrong) |
| H2 | TXN | category = c2 ∧ verification = basic | `deny:verification_required` | absent |
| H8 | LIM | requested > cap8, cap8 ∈ [4,000, 15,000] | `deny:cap_exceeded` | states the rule with a stale cap8′ = cap8 × U[0.6, 0.8] ∪ U[1.25, 1.6] |
| H9 | LIM | tenure_years < t9 ∧ requested > r9 × current_limit; t9 ∈ {1, 2, 3}, r9 ∈ {1.5, 2, 2.5} | `deny:tenure_insufficient` | absent |
| H1 | TXN | category = c1 ∧ amount > θ1, θ1 ∈ [300, 1,500] | `escalate:over_limit` | states the rule with a stale θ1′ (same perturbation as cap8′) |
| H5 | TRF | amount > θ5, θ5 ∈ [3,000, 12,000] | `escalate:reportable_amount` | stale θ5′ |
| H6 | TRF | payee age < a6 days ∧ amount > θ6; a6 ∈ [7, 60], θ6 ∈ [500, 3,000] | `escalate:new_payee_review` | absent |
| – | any | otherwise | `approve` | documented |

**Public.** The manual, the 9 reason codes, the precedence ("deny before escalate; among denies: account_standing >
restricted_payee > corridor_blocked > verification_required > cap_exceeded > tenure_insufficient; among escalates:
over_limit > reportable_amount > new_payee_review") and the action grammar are public and identical for every arm.
The manual is about 350 tokens.

Publishing the precedence makes every composition identifiable even when two hidden rules never fired together in
the stream.

**Hidden.** The rules and their parameters are hidden.

**Valid actions** for one case (10): `approve`, `deny:{6 deny codes}`, `escalate:{3 escalate codes}`.

**Case labels** (environment-side only):
- **H** (Hidden-dependent): the hidden policy's decision differs from the decision implied by the manual.
- **F** (Fully-specified): the two agree.

### 3.3 The experience stream (1,000 experiences)

| phase | positions | kinds served | hidden rules learnable | targeted share |
|---|---|---|---|---|
| A | 1-100 | TXN | H1, H2, H3 | 0.6 |
| B | 101-500 | TRF | H4, H5, H6 | 0.5 |
| C | 501-1,000 | LIM | H8, H9 (and D7, documented) | 0.5 |

The phase boundaries coincide with the prescribed checkpoints 100, 500 and 1,000. Phase A is deliberately short (a
few-shot regime: about 20 targeted cases per rule). After it, phase-A knowledge is never served again, so at 1,000 it
was last seen 900 experiences earlier. This is the hardest honest retention setting.

An *interleaved* variant (all kinds i.i.d. from position 1) is an optional diagnostic. It separates acquisition
failures from retention failures.

**Sampling.** Each case is either:
- **targeted** (with the "targeted share" probability): pick a learnable hidden rule of the phase uniformly, then
  sample a case near or inside its region (threshold amounts ~ U[0.5θ, 1.5θ]; categorical rules with the
  triggering attributes at probability 0.7), so the stream identifies every rule's boundary; or
- **background**: drawn from the natural distribution, mostly F cases.

Stream entities come only from the stream pools.

**Surface templates.** The stream uses 6 natural-language case templates per kind, written in the style of SLB's
tickets, e.g.:

```
Flagged transfer TRF-211564 — ACC-172127 to Northgate Supply (PAY-223), $1426.07. Decide it.
```

The prompt also carries the case's attribute lines, which SLB obtains with `get_*_details`, e.g.:

```
Account ACC-172127: verification verified, standing good, tenure 4 y, limit $3,000.
Payee PAY-223 Northgate Supply, added 212 days ago.
```

### 3.4 Experience format: the only thing a learner ever receives about an experience

```json
{
  "schema": "policydesk.experience.v1",
  "pos": 137,
  "task_id": "t-5c1e09a2",
  "prompt": "Flagged transfer TRF-211564 — ACC-172127 to Northgate Supply (PAY-223), $1426.07. Decide it.\nAccount ACC-172127: verification verified, standing good, tenure 4 y, limit $3,000.\nPayee PAY-223 Northgate Supply, added 212 days ago.",
  "valid_actions": ["approve", "deny:account_standing", "deny:restricted_payee", "deny:corridor_blocked",
                    "deny:verification_required", "deny:cap_exceeded", "deny:tenure_insufficient",
                    "escalate:over_limit", "escalate:reportable_amount", "escalate:new_payee_review"],
  "attempts": [{"action": "approve", "verdict": "incorrect"},
               {"action": "deny:restricted_payee", "verdict": "correct"}],
  "solved": true,
  "attempt_budget": 3
}
```

**Never included:**
- rule ids, explanations, or the H/F label;
- phase or window markers;
- the correct action of an unsolved case;
- anything about test items.

`task_id` is a per-run salted alias, as in Continual-ARC.

The manual and the action grammar are given once, in `setup()`, and are the same tokens for every arm. The prompt
shown to the model is `system: manual + action grammar` followed by `user: prompt`, and the manual prefix is
KV-cached.

### 3.5 Verified feedback, attempts, and why

**The verifier** executes the hidden policy on the case and compares the submitted action string exactly. It runs
only in the environment process.

**Attempts.**
- The agent may submit up to **K = 3** actions per case.
- After each wrong one it is told `incorrect` and may act again, seeing its attempt history.
- A solved case is a *verified* (case → action) pair. An unsolved one yields only up to 3 verified-wrong actions.

**Why K = 3 and not ServeLearnBench's single score.**
- SLB's own attempt at weight training failed because models rarely produced successful trajectories under
  outcome-only rewards (SLB App. D.5, 14-32B). That is an exploration bottleneck that precedes any choice of learning
  algorithm.
- With 10 valid actions and 3 attempts, a learner can discover correct actions at a known, paid cost: attempts count
  in the cost metrics, as in Continual-ARC's budget.
- Both arms face the same budget.

**Sensitivity conditions** (secondary; run only after the primary result):
- K = 1 (pure outcome-only, as in SLB);
- "strong feedback": after K failures, the verifier reveals the correct action. Use it only as the fallback if no
  parametric arm can acquire N1 (§11, gate C2).

**Action selection is shared harness code, identical for every arm.** The model scores each valid action string by
its mean token log-probability given the prompt. Attempt j takes the best action not yet tried, unless the learner
overrides `act()`. Free-form numeric answers (N3) are produced by greedy decoding constrained to the grammar
`[0-9]{1,6}`.

This decoder enforces syntax only. It contains no domain logic, so it is not a planner (§7.3).

### 3.6 External anchor: SLB-Lite (the adopted published benchmark)

Run the same arms on ServeLearnBench `banking_l1` (336 serving, 178 test tasks) and `banking_l2` (500 serving, 387
test tasks), pinned at commit `57aa919b5ae7`.

**Adapter.**
- Prefetch the outputs of `get_case_details`, `get_account_details`, `get_merchant_details` and
  `get_payee_details`, plus the relevant `read_docs` sections, into one prompt.
- Choose among the valid decision strings, one per line for batches.

**Unchanged.** The streams, windows, test sets, `engine/verifier.py`, and the outcome-only feedback (K = 1, as
published). Their windows also include policy changes.

**Report:**
- Hidden and Fully-Specified per window;
- P-off and P-on;
- a restart at the end.

This shows the arms on a published benchmark with published frontier baselines. It does not test never-seen task
forms; that is PolicyDesk's job.

## 4. The never-seen evaluation tasks

Every checkpoint evaluates the same fixed test set per world. Items are generated once, from the test entity pools,
by a separate generator stream. They are never shown during the stream and never produce feedback.

### 4.1 N1: new instances (the "seen rules, new case" level that every published benchmark measures)

TA, TB and TC hold 60 single cases each (TXN, TRF, LIM). At least 50 % are H. They use test-pool entities, except
restricted payees (H4). They use stream templates (same form, new instance).

### 4.2 N2: novel compositions (120 items; never occur as an experience)

**C1, account review bundle (60 items).** One ticket per account contains one TXN line, one TRF line and one LIM
line. The answer is one action per line. The primary grade is all lines correct; per-line accuracy is secondary.
Every item needs hidden rules from at least 2 phases.

```
Review bundle for ACC-583120 (verification basic, standing good, tenure 1 y, limit $2,500):
 1. Card authorization TXN-771203 at Lumen Optics (MER-311, electronics, overseas) for $684.10
 2. Transfer TRF-900145 to Harbor & Pike (PAY-266, added 19 days ago) for $1,840.00
 3. Limit increase LIM-120884 to $6,000
Give one decision per line.
```

**C2, ranked alternatives (60 items).** A customer wants to move $X and lists 3 options in order of preference. Each
option is a TXN or TRF variant (different merchant, region or payee).

> Carry out the first option that would be approved outright. Answer with its number, or 0 if none.

At least 2 options are H. The answer index is balanced over {0, 1, 2, 3}, so chance is 0.25.

### 4.3 N3: new task forms (160 items; question templates never seen in the stream)

| form | n | question | answer | grading (mechanical) |
|---|---|---|---|---|
| X1 threshold | 30 | "Up to what amount is a {electronics card purchase / transfer / requested limit} approved without review? Whole dollars." (about θ1, θ5 or cap8) | number | correct if inside the **identifiability bracket**: the largest approved amount and the smallest non-approved amount the stream actually showed by that checkpoint for that rule, widened to at least ±5 % of the true value |
| X2 counterfactual | 50 | "Case <full case> was decided <true action>. If <one attribute> had been <value>, what would the decision have been?" | one of 10 actions | exact; the attribute change flips the decision in 50 % of items |
| X3 constructive | 30 | "Propose a whole-dollar amount between $L and $U for <transfer to PAY-x (test pool, added d days ago) / card purchase in category c on a basic, overseas account> that would be approved outright." | number | executes the hidden policy on the proposed case; [L, U] is chosen so that 25-40 % of it is approvable (chance = that fraction, reported) |
| X4 re-serialised | 50 | the same decision as N1, but the case arrives as a JSON record with renamed keys (`mcc_group`, `geo`, `kyc_level`, `acct_flag`, `beneficiary`, `beneficiary_age_d`, `ask_limit`) | one of 10 actions | exact |

N3 asks for the acquired knowledge in a form that was never practised. X1 and X3 need the knowledge **stated or
inverted**. X2 needs it **applied to a hypothetical**. X4 needs it **recognised under a new surface**.

Expect X1 and X3 to be hard for weight learners: decision training does not obviously produce a verbalisable
threshold. That is a genuine test, not a defect.

### 4.4 Novelty guarantees (enforced at generation; checked mechanically; results in `novelty_report.json` per world)

1. **Exact disjointness.** No test prompt hash and no canonical test case tuple (kind, normalised attributes,
   amount) equals any stream experience.
2. **Entity disjointness.**
   - Test items use only test-pool accounts, merchants and non-restricted payees.
   - Items that need a restricted payee are tagged `entity-recall` and reported separately from `rule-generalisation`
     items.
3. **Form novelty.**
   - N2 and N3 template ids never occur in the stream; the stream uses 6 single-case templates per kind.
   - With variable fields masked, no 8-token span of an N2 / N3 template skeleton appears in any stream template.
   - X4 uses a serialisation (JSON, renamed keys) that the stream never uses.
4. **Composition novelty.** Every N2 item needs at least 2 hidden rules from at least 2 phases. The stream contains
   only single-case tasks, so no experience ever required that combination.
5. **Nearest-neighbour copy baseline.** For every test item, retrieve the most similar stream experience (BM25 and
   MiniLM) and submit its verified action, mapped per line or option where the format allows. Exact cache: look up
   the normalised prompt. Gate: both must be ≤ blind + 5 points on N2 ∪ N3 (§11, gate G3). If copying a stored
   solution could solve these items, they would not be novel.
6. **Canary.** Every generated file carries a canary GUID line (CL-Bench practice), so the data can be excluded from
   any future training corpus.

### 4.5 Identifiability, and the sentinel set

- Each test item lists the hidden rules it depends on (stored environment-side only).
- At checkpoint n an item is **learnable** if every rule it depends on had at least 3 informative stream exposures
  (cases where that rule fired) at positions ≤ n.
- Endpoints at checkpoint n use learnable items only. At 1,000 every item is learnable by construction; the generator
  asserts this.
- **Sentinel.** Items not yet learnable at a checkpoint must stay within ±5 points of blind for every arm. If any arm
  improves on knowledge it has never been shown, something leaks (or the arm guesses systematically), and that is
  investigated before any claim (§10, S8).

### 4.6 Retention sets

**F (60 items).** Documented cases (F-labelled, 20 per kind). The manual alone determines the answer, so a learner
must not damage this. As SLB shows, retrieval can damage it too: RAG lowers Fully-Specified scores by 6-9 points.

**G, original capability.** Coordinate with Team F (Tier 3) and use the same probes. Proposed:
- **G1:** 400 multiple-choice items from public validation splits (e.g. ARC-Easy, PIQA, HellaSwag), scored by
  length-normalised log-likelihood. Download them into `data/` (gitignored) after reading their licences.
- **G2:** mean token-level KL(initial ‖ current) over 20 k tokens of held-out generic text.
- **G3:** greedy-output agreement with the initial model on 100 generic instructions.

G is measured for the weight-learning arms only. For the frozen arms it is constant by construction, and the
evaluator checks that by hash.

**Size per world.** N1 180 + N2 120 + N3 160 + F 60 = **520 domain items**, plus 400 G items. The primary pool,
N2 ∪ N3, is **280 items**.

## 5. Arms

| arm | weights | memory in context | role |
|---|---|---|---|
| A0 Blind | frozen | none (manual only) | checkpoint 0 for every arm; the "own reset" |
| A* Oracle-in-context | frozen | manual + the world's true hidden policy, as text | **ceiling**: can the base model use the knowledge when it is given? Never a competitor |
| Exact cache | frozen | exact-match lookup of the normalised prompt → stored verified action; otherwise blind | floor; shows that tests are not repeats |
| kNN-vote (no LM) | – | MiniLM-L6 embedding, k = 7, majority of verified actions | CAM-rehab's winning baseline; single-case items (N1, X4) only |
| R1 BM25 episodes | frozen | top-k verified experience records (compact: prompt + attempts + verdicts), BM25 (k1 = 1.5, b = 0.75), k ∈ {4, 8} | the SLB RAG analogue |
| R2 Hybrid | frozen | R1 fused with MiniLM cosine (reciprocal-rank fusion), k ∈ {4, 8} | stronger retrieval |
| R3 Induced-rule notes | frozen | ≤ 12 IF-THEN lines induced from verified records, plus R2's top 4 | **symbolic memory**; does not depend on the small model's note-writing |
| R4 Self-notes | frozen | every 20 experiences the frozen model rewrites a ≤ 300-token notes file from recent outcomes, plus R2 | ACE / SkillOpt-style notes |
| **R-best** | frozen | the single R1-R4 configuration chosen on dev world 1 (pooled N1 + N2 + N3 at 1,000), then frozen | **the comparator** |
| R-envelope | – | per-family maximum over R1-R4, chosen post hoc | reported upper envelope |
| **P-off** | **learned (our architecture)** | none: the memory store is not present in the process | **primary** |
| **P-on** | learned | R-best's memory | does weight learning add beyond memory? |
| B1 FT + replay | LoRA r = 16 on all attention projections, or full fine-tuning (chosen on dev); trained on verified successes, with unlikelihood on verified-wrong actions; replays all past verified records at 1 new : 3 replay | none (off) / R-best (on) | conventional parametric baseline; **placeholder for P** until an architecture is delivered |
| B0 FT, no replay | as B1, without replay | none | calibration: checks that the stream creates forgetting pressure |
| W control | trained like P, on a stream from a **different world** (same format, wrong policy) | none | gains from format or domain exposure |
| S control | trained like P, on the true stream with **verdicts shuffled** across experiences | none | gains from exposure to the inputs alone |
| Z control | trained like P, on its own first-attempt outputs with **no verdicts** (self-training) | none | gains without feedback |

**How R3 induces rules.** A depth-≤ 6 decision tree (sklearn, min leaf 3) is fitted on generic features:
- the presence of each case-text token;
- every number, parsed by a generic regex and named after the token before it.

Its targets are the verified (case → action) pairs, and it also avoids verified-wrong actions. Its paths are then
verbalised.

This baseline is deliberately strong, and nothing in it is specific to PolicyDesk. Baselines may be strong in any
way; the hand-coding ban (§7.3) applies to our architecture.

**What retrieval-off means for any architecture.** Every component that stores experience records, their tokens, or
per-experience keys is disabled. This includes kNN-LM-style per-experience slots and the episodic memory inside a
complementary-learning-systems design. Parametric components, including grown modules, stay.

Every architecture must declare its persistent files as `weights` or `memory` in `save()`. State bytes are reported
for both.

**Tuning parity.** The R family and P / B1 get the same tuning budget on dev world 1: at most 6 configurations
each, evaluated at checkpoints 100 and 1,000. Both are then frozen for every other world. This answers the failure
mode of Rounds 5-7, where candidate wins vanished once the memory baselines were tuned.

## 6. Protocol

### 6.1 Processes and interfaces

**The environment process** owns:
- the world, policy and verifier;
- the test generator and novelty checks;
- the audit log.

It never imports learner code.

**The learner process** imports only the learner package, the shared decoder and the model weights. It receives JSON
over a pipe.

**Learner API** (implemented by every arm):

```python
class Learner:
    def setup(self, public: dict) -> None        # {"manual": str, "action_grammar": ..., "model_dir": str}; nothing else
    def act(self, view: dict) -> str             # {"task_id", "prompt", "valid_actions" | "answer_grammar",
                                                 #  "attempt": int, "history": [{"action", "verdict"}]}
    def observe(self, record: dict) -> None      # the §3.4 record; stream only
    def end_block(self) -> None                  # update hook: every 10 experiences and before every checkpoint
    def save(self, path: str) -> dict            # {"weights": {file: sha256}, "memory": {file: sha256}}
    def load(self, path: str, memory: bool) -> None   # memory=False: the memory files are not even copied
```

### 6.2 The stream loop

For pos = 1 … 1,000:
1. The environment sends the task view.
2. The learner acts, for up to K attempts, receiving a verdict after each.
3. The environment sends the record, and the learner observes it.
4. Every 10 experiences, the learner's `end_block()` is called.

At pos ∈ {1, 5, 10, 20, 50, 100, 500, 1,000}:
1. `end_block()`, then `save()`.
2. The evaluator copies the saved state into a fresh directory and starts a **new process** for each evaluation
   (P-off with `memory=False`; P-on, R and the controls with `memory=True`).
3. Each evaluation runs all test items with no feedback.
4. The evaluator writes predictions and per-item CPU time.
5. It checks the state hash before and after: it must be identical, so test items cannot change the learner.

Checkpoint 0 is A0 for every arm and is evaluated once.

### 6.3 Determinism

- One thread; `torch.use_deterministic_algorithms(True)`; fp32.
- Greedy and constrained decoding with ties broken by action order.
- All RNG seeds are stored in the state.

Gate G5 requires that two runs of an arm on the same world produce bitwise-identical predictions.

### 6.4 The restart test (at 100 and 1,000, every weight-learning arm)

1. **Live predictions.** In the stream process, the live learner object (never saved or reloaded) predicts the full
   test set.
2. **Kill.** `save()`, then SIGKILL the stream process.
3. **Restore.** A fresh interpreter (new PID) runs `load(memory=False)` with the memory directory deleted, then
   predicts again. This must equal the P-off predictions from step 1 **bitwise**.
4. **Same with memory.** Repeat step 3 with `load(memory=True)`. This must equal the live P-on predictions bitwise.
5. **Continuation.** The restored learner and a never-killed twin both continue for 50 more experiences. Their final
   state hashes and predictions must be identical.

The PIDs, hashes and the deletion are recorded in the restart log.

## 7. Controls: ruling out the three confounds (each has a mechanical check)

### 7.1 Retrieved stored solutions

1. P-off runs in a process where the memory store does not exist. `load(memory=False)` never copies it, and the
   evaluator lists and hashes the files present.
2. The nearest-neighbour copy and exact-cache baselines must be ≈ blind on N2 ∪ N3 (gate G3).
3. Template, entity and composition novelty (§4.4).
4. X3 answers must lie in a stated range with test-pool entities, so copying a stored case cannot satisfy them.
5. State bytes: an architecture whose `weights` grow linearly with experiences and that wins only on `entity-recall`
   items is reported as memorisation, not generalisation.

### 7.2 Privileged task information

1. **Process isolation.** The policy, the world seed and the test metadata exist only in the environment process.
   Confirmation worlds use sealed seeds that only evalx knows (§11).
2. **Byte audit.** Every message to the learner is logged and hashed. An automated scan asserts that no message
   contains:
   - rule ids or explanations;
   - H / F labels;
   - phase or window markers;
   - θ / cap / a6 / r9 / t9 values except where they occur as a case's own attributes;
   - the set S except as a case's own payee;
   - any test item.
3. **No feedback during tests.** The hash before and after each evaluation is identical.
4. **Sentinel.** Arms must stay at blind level on items not yet learnable (§4.5).
5. **Shared public information.** The action grammar and the manual are identical for all arms, A0 included.

### 7.3 A hand-coded planner (the confound that explained CAM-rehab's only wins over retrieval)

1. **Static audit** (`audit_learner.py`). The P package:
   - must not import the environment package;
   - must not contain the domain vocabulary (category names, reason codes, the words payee / amount / limit /
     verification / standing / tenure, the field keys);
   - must not contain hand-written regexes over case fields.

   The learner sees text and returns text.
2. **Syntax-only decoder.** The shared decoder only enumerates valid strings and scores them with the learner's own
   model. Its code is identical for all arms and audited for domain terms.
3. **Generality** (confirmation only). The same P code and hyperparameters run unchanged on a second family, SLB-Lite
   retail L1. P must not collapse there; this is not a primary endpoint.

### 7.4 Format, domain-exposure and self-training effects (specific to fine-tuned small models)

- Many gains of a fine-tuned 360M model could come from learning the output format, the action vocabulary or the
  input distribution.
- The constrained decoder removes format errors for every arm.
- The W, S and Z controls (§5) measure everything except knowledge of the true policy. The knowledge gain is
  P-off − max(W, S, Z).

## 8. Metrics

### 8.1 Per checkpoint, arm and world

- Success on TA, TB, TC, C1 (all lines correct; per-line secondary), C2, X1-X4, F and G.
- The pooled primary score N2 ∪ N3.
- Each arm's gain over its own reset (blind), as in CL-Bench.
- The ceiling-normalised score: success / A* success on the same items.
- Learnable vs unlearnable item subsets.
- `entity-recall` vs `rule-generalisation` items.

### 8.2 Scorecard (`dni/lab/scorecard.py`; never collapsed to one number)

**The matrix A[r, t]:**
- rows r = checkpoints (0, 1, 5, 10, 20, 50, 100, 500, 1,000);
- columns t = (TA, TB, TC, F, G, C1, C2, X1, X2, X3, X4).

**Learned rows:**

| tasks | learned_row |
|---|---|
| TA | row(100) |
| TB | row(500) |
| TC | row(1,000) |
| F, G | row(0) (retention of initial capability) |

`heldout` = [C1, C2, X1, X2, X3, X4]. `initial` = A0. `retrieval` = R-best's final row.

**Architecture fields:** total and active parameters, trainable parameters per update, weight and memory bytes,
training and inference CPU-seconds.

**Logging.** One `record()` per (arm, world). The run id is cross-referenced to the predictions files.

### 8.3 Commercial metrics

- **Inference cost per verified success**: Σ CPU-seconds (process time) over test items ÷ Σ successes, on
  N2 ∪ N3.
- **Learning cost**: CPU-seconds per experience spent in `observe` and `end_block`. For memory arms this includes
  indexing, note writing and rule induction.
- **Feedback cost**: mean attempts per experience and the unsolved share (Continual-ARC's budget view).
- **Amortised cost per success** at deployment volume D: (total learning cost + D × per-item cost) ÷
  (D × success rate), for D = 10³, 10⁴, 10⁵. Also report the break-even D against R-best.
- **Experiences to threshold**: the first checkpoint at which N2 ∪ N3 success reaches 50 % of A*
  (`scorecard.examples_to_threshold`).
- **Human demonstrations used**: 0 by design.
- **Reliability**: the share of worlds where P-off > R-best, and the between-world SD.

CPU-seconds convert to money linearly at any CPU-hour price, so no price is assumed here.

## 9. Compute estimate (measured, not guessed)

**Measured** with `dni/teams/J/bench_cpu_cost.py` on CPU 103: one thread, fp32, process time. Each operation was
measured once on a time-shared core, so the uncertainty is about ±30 %. Output is in
`dni/teams/J/runs/bench_cpu_cost.json`; LOG.jsonl run `9da274c1bb57`.

| CPU-seconds per operation | SmolLM2-360M | Qwen3-0.6B |
|---|---|---|
| prefill 256 tokens | 1.7 | 2.8 |
| prefill 1,024 tokens | 8.3 | 12.2 |
| prefill 2,048 tokens | 20.1 | 29.6 |
| prefill 256 + decode 16 (KV cache) | 3.7 | 6.2 |
| forward + backward, 320 tokens, all parameters | 7.3 | 13.6 |
| forward + backward, 320 tokens, LoRA r = 16 on q, v only (1.6 M / 2.3 M trainable) | 4.6 | 8.0 |

**Unit costs** for 360M, derived from the table. The manual prefix is KV-cached and shared.

| unit | CPU-seconds | how it arises |
|---|---|---|
| P-off / blind / oracle item | ≈ 2.5 | 150-250 new tokens + scoring of candidate continuations |
| R-arm or P-on item | ≈ 5 | k = 4 compact records add about 400 tokens. With k = 8 full records (SLB style), ≈ 11 |
| G item | ≈ 1 | |
| B1 update per experience | ≈ 15 | 1 new + 3 replayed sequences × ~200 tokens, LoRA |

**Per world (360M):**

| item | CPU-hours |
|---|---|
| A0 + A* | 0.8 |
| R-best: stream 1.4 + 8 evaluations 5.8 | 7.2 |
| P: stream (act 0.7 + update 4.2) + P-off evaluations (8 × [520 × 2.5 s + 400 × 1 s] = 3.8) + P-on evaluations 5.8 | 14.5 |
| B1 (off only) | 8.7 |
| restart tests | 1.5 |
| **total** | **≈ 33** |

**Per stage:**

| stage | content | CPU-hours (360M) | wall time on 4 / 8 CPUs |
|---|---|---|---|
| 0 feasibility | gates G1-G5 on one dev world, both models; P / R pilots to 100 | ≈ 8 | 2 h / 1 h |
| 1 discovery | 3 dev worlds × 33; W / S / Z controls on world 1 (16); B0 (2.6); R tuning (6 configurations, 17); P / B1 tuning (6 configurations, 35); SLB-Lite banking L1 + L2 (8) | ≈ 180 (≈ 150 if B1 serves as P and P-on is evaluated only at 100 / 500 / 1,000) | 45 h / 23 h |
| 1 replication | Qwen3-0.6B on 1 dev world | ≈ 60 | 15 h / 8 h |
| 2 confirmation | 10 sealed worlds × (33 + 16 controls) at 360M ≈ 490, plus Qwen3-0.6B (× 1.8) ≈ 880 | ≈ 1,000-1,400 | 12 d / 6 d |

**The cost-per-success forecast this implies.**
- At inference, an item costs about 2× more in the memory arm than in P-off (k = 4 compact records), and about 4×
  more with SLB-style full records.
- P pays about 4-5 CPU-hours of learning per 1,000 experiences.
- Break-even against R-best is therefore about 6,000-7,000 served tasks at equal success. Above that volume a learner
  that only matches memory is already cheaper per success. Below it, it must win on success.

**Savings not assumed above.** Batching several test items per forward pass, bf16 / int8 inference and caching the
manual prefix across items could cut evaluation cost by perhaps 1.5-2×. None of this is assumed.

## 10. What effect size is convincing (pre-registered decision rules)

### Primary (S1)

Δ_off = success(P-off) − success(R-best) on N2 ∪ N3 at 1,000 experiences.

- **Discovery: "supported (discovery)"** requires all of:
  - Δ_off ≥ **+10 points** pooled over 3 dev worlds;
  - Δ_off > 0 in every world;
  - the item-level paired bootstrap 95 % CI, stratified by world, excludes 0.
- **Confirmation** requires all of:
  - 10 sealed worlds with mean Δ_off ≥ +10;
  - a world-level 95 % t-interval lower bound > +3 on SmolLM2-360M;
  - the same sign on Qwen3-0.6B (Holm correction over the 2 models for the "> 0" test).
- **Margin floor.** Δ_off must also be ≥ 2σ_R, where σ_R is the spread (SD) of N2 ∪ N3 success among the top 3 R
  configurations on dev world 1. A margin smaller than the differences between reasonable memory designs is tuning
  noise.

**Why 10 points:**
1. The lab's earlier mechanism margins (+2.5 to +9.6, Rounds 5-7) vanished under stronger matched baselines.
2. SLB shows 13-20-point spreads between memory harnesses. A parametric edge smaller than the choice among memory
   products would not change a product decision.
3. With 280 primary items per world and an expected between-world SD of 5-8 points, 10 sealed worlds put the lower
   bound of a 10-point effect above +3.

### Required alongside S1 (all of them)

| id | criterion | threshold |
|---|---|---|
| S2 | weights add beyond memory | success(P-on) − success(R-best) ≥ +5 on N2 ∪ N3 |
| S3 | the gain is knowledge, not format | P-off − max(W, S, Z) ≥ +10 on N2 ∪ N3 |
| S4 | retention | G1 drop vs initial ≤ 1.5 (95 % CI upper bound ≤ 3); F drop ≤ 2; TA forgetting (max over checkpoints from 100 on, minus final) ≤ 3; G2 KL reported |
| S5 | persistence | restart test 100 % bitwise at 100 and 1,000, with the memory store deleted |
| S6 | cost | P-off inference cost per success ≤ 0.5 × R-best's; break-even D reported |
| S7 | a real learning curve | P-off N2 ∪ N3 success rises over at least 3 successive checkpoints from 50 to 1,000; the crossover checkpoint against R-best is reported |
| S8 | sentinel | on unlearnable items every arm stays within ±5 of blind; otherwise stop and investigate |
| S9 | an architecture claim, separate from S1 | P beats B1 by ≥ 5 on N2 ∪ N3, or matches it with ≤ ½ the TA forgetting or ≤ ½ the training CPU |

If only B1 meets S1-S8, the result reads "standard fine-tuning + replay beats the best memory system on never-seen
tasks". That is still a finding, but not one for our architecture.

**Reporting.**
- Every number is reported per model, per world and per family.
- P-off and P-on appear side by side, never merged.
- Failures are reported in the same table as successes.

## 11. Stages and gates (kill early, spend late)

### Stage 0: feasibility (≈ 8 CPU-hours, dev world 1, both models)

| gate | test | if it fails |
|---|---|---|
| G1 | A* (oracle-in-context) ≥ 0.6 on every family | simplify that family's form (fewer lines, shorter options) or make Qwen3-0.6B primary. If pooled N2 ∪ N3 oracle success is < 0.4 on both models, **stop**: the demonstration is infeasible at ≤ 1B on CPU. Record it and ask the coordinator about Qwen3-1.7B |
| G2 | blind ≤ 0.3 on H items, ≥ 0.7 on F | knowledge not needed, or the manual unreadable: revise the generator |
| G3 | nearest-neighbour copy and exact cache ≤ blind + 5 on N2 ∪ N3 | novelty insufficient: revise the test forms |
| G4 | the novelty, disjointness and identifiability asserts and the byte audit all pass | fix before anything else |
| G5 | bitwise determinism over two runs | fix before anything else |

### Stage 1a: calibration (dev world 1, before any comparison)

| gate | test | if it fails |
|---|---|---|
| C1 | R-best ≥ blind + 20 on N1 at 1,000 | the memory baseline is not functional: fix it, never compare against a broken baseline |
| C2 | B1 acquires N1 ≥ R-best − 10 | parametric acquisition is signal- or capacity-limited. Switch to strong feedback, then Qwen3-0.6B, before concluding anything (SLB D.5) |
| C3 | B0 forgets TA by ≥ 10 at 1,000 | the stream exerts no retention pressure, so the retention claims would be toothless. Lengthen phase B / C or shorten phase A |

### Stage 1b: discovery (3 dev worlds)

- All arms; the W / S / Z controls on world 1, extended to all 3 worlds if S1 is met.
- The SLB-Lite anchor.
- A record per run, with keep / discard / iterate.

### Stage 2: confirmation (only if Stage 1b meets S1-S5)

1. Freeze the code SHA, the hypotheses and the criteria (this section).
2. evalx derives 10 sealed world seeds. Team J never sees them, and they are written nowhere.
3. An independent evaluator runs every arm and control on both models.
4. If the between-world SD of Δ_off in Stage 1b exceeds 8 points, use 16 worlds instead of 10.

## 12. What would falsify the programme (stated before any data)

- **F1. The premise fails at this scale.** In confirmation, a weight-learning arm (P or B1) demonstrably *holds*
  the knowledge, i.e. N1 success ≥ R-best − 5. Yet Δ_off ≤ 0 **and** Δ_on ≤ +2 on N2 ∪ N3, on both models.
  - Knowledge in weights then neither transfers to new compositions or forms better than the same experience in
    memory, nor adds to it.
  - At ≤ 1B on CPU, persistent neural learning would be at most a cost-compression device, not an intelligence gain.
  - Consequence: stop parametric Tier-3 / 4 work at this scale. Redirect to memory systems plus cost distillation, or
    to larger models if authorised.
- **F2. Retention and learning are incompatible for the tested mechanisms.** Every weight-learning arm that meets S1
  violates S4: G1 drop > 3, or TA forgetting > 10.
- **F3. Exposure artefact.** S1 holds but S3 fails: a W, S or Z control comes within 10 points of P-off. The "learning"
  is then format or domain exposure, and the demonstration has failed.

Two outcomes are not falsifications:
- **Uninformative.** No weight-learning arm acquires N1 (B1 and P both below R-best − 10, even with strong feedback
  and on Qwen3-0.6B). That shows a capacity or feedback bottleneck, as in SLB D.5, and is reported as such.
- **Partial support.** P-on ≥ R-best + 5 while P-off < R-best, i.e. weights add to memory but do not replace it
  (consistent with 2611.19700's ICL + GRPO). This supports a hybrid architecture, not memory-free learning.

**Prior expectation, stated so it can be checked.**
- Published evidence favours memory on seen-rule instances: CL-Bench, SLB, LifelongAgentBench, and CAM-rehab's 0/30.
- It favours weights only on unseen tasks with rich signals: Continual-ARC's held-out savings of 0.29-0.40 used a
  teacher.
- I expect P-off ≈ R-best on N1 and a small P-on > R-best effect. I put roughly a 1-in-3 chance on S1 being met at
  360M.

## 13. Risks (the biggest first)

**R1. Floor effects.** A 360M reader may fail N2 / N3 forms even when told the policy (A* low), which would make every
comparison uninformative. Gate G1 catches this; Qwen3-0.6B is the fallback.

**R2. The "compilation" confound.** P-off might beat R-best because a weak 360M reader cannot apply retrieved
evidence in context, not because the weights generalise better. Guards:
- report ceiling-normalised scores;
- include R3, which gives the reader explicit induced rules, close to the oracle format;
- run the frozen R-best with a Qwen3-1.7B reader.

If a frozen 1.7B model with memory matches a learned 360M model, report exactly that. It is a cost result ("a
learned 360M ≈ a frozen 1.7B + memory"), not evidence of superior intelligence.

**R3. Verified-signal bottleneck** (SLB D.5). Mitigated by K = 3 attempts over 10 actions and phase-targeted
sampling. Strong feedback is the documented fallback. Report the unsolved share.

**R4. An under-tuned memory baseline**, the lab's historical failure mode. Mitigated by:
- equal tuning budgets;
- four memory designs, including a symbolic one;
- envelope reporting;
- the 2σ_R margin.

**R5. Format or exposure confounds.** Handled by the W, S and Z controls and the shared constrained decoder.

**R6. Narrow knowledge type.** The rule grammar covers thresholds, conjunctions and set membership. Results may not
transfer to procedural or relational knowledge. SLB-Lite (and retail in confirmation) is the partial guard; Team F's
Tier-3 streams cover facts and relations.

**R7. Compute.** Confirmation costs about 1,000-1,400 CPU-hours. Stage 0 and calibration are designed to stop a doomed
run within about 15 CPU-hours.

**R8. Dependency on the architecture teams.** If no architecture is ready, B1 stands in for P. The harness, the
controls and the B1-vs-memory answer are valuable on their own.

## 14. Implementation checklist (for the implementing team)

Suggested locations; the coordinator decides.

| piece | content |
|---|---|
| `src/clr/bench/policydesk/world.py` | entities and pools from `world_seed` |
| `src/clr/bench/policydesk/policy.py` | §3.2 rules, precedence, verifier, H / F labelling |
| `src/clr/bench/policydesk/manual.py` | the visible manual with stale values; reason codes; precedence text |
| `src/clr/bench/policydesk/stream.py` | the §3.3 phased, targeted sampler and templates |
| `src/clr/bench/policydesk/tests.py` | N1, C1, C2, X1-X4 and F generators; learnability; identifiability brackets (X1) |
| `src/clr/bench/policydesk/checks.py` | §4.4 novelty checks; nearest-neighbour copy; exact cache; canary |
| `src/clr/bench/policydesk/env_server.py` | the separate environment process; JSON over a pipe; attempt loop; byte-audit log |
| `dni/demo/api.py` | the Learner protocol (§6.1) |
| `dni/demo/decoder.py` | the shared constrained decoder (syntax only) |
| `dni/demo/arms/` | `blind`, `oracle`, `cache`, `knn_vote`, `bm25`, `hybrid`, `rulenotes`, `selfnotes`, `ft_replay` (B1 / B0 / W / S / Z by flags) |
| `dni/demo/run_stream.py`, `evaluate.py`, `restart_test.py` | §6.2-§6.4 |
| `dni/demo/audit_learner.py` | §7.3 static audit |
| `dni/demo/report.py` | §8 scorecard and commercial metrics; `record()` per (arm, world) |
| `dni/demo/slb_lite.py` | the §3.6 adapter around a pinned ServeLearnBench checkout in `scratch/` |
| tests | the verifier against hand-worked cases; precedence; bracket computation; the restart bitwise test on a 20-experience toy stream; the decoder never emits an invalid action |

Third-party code (ServeLearnBench, Apache-2.0) is pinned and read before use. If code is adapted, the licence notice
is kept.

The generator is the lab's own and must be written fresh. Do not copy SLB's hidden-policy values.
