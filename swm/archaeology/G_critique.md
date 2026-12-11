# Team G: independent scientific critique of "Continual learning is world modeling"

Author: Team G (archaeology track). Date: 2026-12-09. LLM API spend: **$0.00** (none was used).
Target: NeoCognition, *Continual learning is world modeling* (December 2026),
https://neocognition.io/blog/continual-learning-is-world-modeling, together with the ApprenticeBench blog
(https://neocognition.io/blog/apprentice-bench) and the arXiv records of the external benchmarks it uses.

The job here is to **falsify or weaken** the blog's interpretations, not to confirm them. Where the blog's
choices are conservative, or its data supports it better than it claims, Section 5 says so.

Evidence labels used throughout:
- **[V]** verified: the blog says it, or its embedded figure data contains it (quoted or exact numbers).
- **[V-AB]** verified in the ApprenticeBench blog. **[V-arXiv]** verified in arXiv metadata.
- **[D]** derived: my arithmetic on the blog's own figure data (script and output in `raw/G/derived_numbers.txt`).
- **[I]** inference: my interpretation. The confidence level is stated each time.

---

## 0. Sources, provenance, and what does not exist

- Both blog pages are single-page apps. Their text and **the exact numbers behind every figure** sit in the JS
  chunks `assets/ContinualLearning-qAUkiFIb.js` and `assets/ApprenticeBench-Cf2UtkxK.js`. I extracted them to
  `raw/G/blog_continual_learning_text_and_figure_data.txt` and `raw/G/apprenticebench_blog_prose.txt`.
  All numbers below come from that figure data, not from reading charts by eye.
- **There is no paper, technical report, code, prompt, DSL specification, released SWM, or expert-phase dataset.**
  `/research` lists only earlier OSU-NLP-lineage work (MMMU, Mind2Web, SkillWeaver, HippoRAG, and others) plus the
  ApprenticeBench blog. The expert phase was created for this post: "We extended the benchmark with the expert phase" [V].
  No confidence intervals, seeds, hyperparameters, harness details, or ablations are published.
- External benchmark records [V-arXiv] (`raw/G/arxiv_metadata.txt`):
  - ServeLearnBench, arXiv 2610.07792, by H. Zheng, Y. Di, R. Sadhukhan, S. Jin, B. Chen. No author overlap with
    NeoCognition is visible, so it is independent.
  - OSWorld 2.0, arXiv 2606.29537. The 36 authors include **Yu Su and Boyuan Zheng** (OSU-NLP / NeoCognition lineage).
    The ApprenticeBench blog names OSWorld 2 among "our" benchmarks [V-AB], so OSWorld is not an independent check.
  - AutomationBench, arXiv 2604.18934, by D. Shepard and R. Salimans (Zapier). Independent.
- What I ran: only arithmetic on the published figure data, plus page and metadata fetches. Nothing could be re-run:
  the method, data and harness are all unavailable.

---

## 1. Summary of findings (most severe first)

1. **The headline "small model reaches frontier" comparison does not hold the teacher fixed (Critical).**
   - Fig. 1 compares each model's **own** memory notes against **one shared SWM** ("one SWM is learned through the
     apprentice phase and used by all the models") [V].
   - The blog never says which model built that SWM. The evidence strongly suggests Opus 5.5 [I, strong]:
     Fig. 6 shows an "Opus 5.5 with an SWM" learning run; Fig. 8 gives identical SWM learning spend for the Qwen and
     DeepSeek panels; and $3.12 of learning spend per task is about 22× DeepSeek's own expert-phase cost per task.
   - The blog's own Fig. 5 contains a fair comparison, with DeepSeek and Haiku using **Opus's** memory notes [V]:
     - DeepSeek with Opus's notes scores **66% at $0.67**. With its own notes it scores 39%.
     - Haiku with Opus's notes scores **61% at $2.56**. With its own notes it scores 9%.
   - Breaking down the claimed 1/90 cost [D]:

     | Step | Change in success | Cost factor |
     |---|---|---|
     | Model swap, keeping Opus's notes (Opus to DeepSeek) | 88% → 66% | 18.3× cheaper |
     | SWM instead of notes, on DeepSeek | 66% → 86% (+20 pts) | 4.7× cheaper |

   - Conclusion: holding the teacher fixed, the SWM effect is about **+20 points and 4.7× cheaper**, not +47 points and
     86×. That is still large, but it is "a small model **executing** a frontier-built SWM". No small model **learned**
     anything in any reported experiment.
2. **On the only comparison with matching builder, executor and teacher (Opus with notes vs Opus with SWM), accuracy
   does not change measurably (Medium).**
   - Success is 88% vs 91%. That is 3 tasks out of 100, unpaired z ≈ 0.7 [D].
   - Cost falls 4.4× ($12.29 to $2.81).
   - The defensible claim is **cheaper execution once learning is done**, not "better".
3. **Per-task costs leave out learning (High for the cost claims).**
   - DeepSeek's $0.14 excludes the $312.19 learning run [V: Fig. 8 shows learning spend on its own axis].
   - Over 100 expert tasks, DeepSeek with SWM costs **$3.27/task** including learning. Opus with notes costs
     $23.27/task including its own $1,098 learning run. The ratio is **7×, not 90×**. It reaches 29× only at 1,000
     tasks [D].
   - Against Opus with SWM, the small-model saving is only 1.8× at 100 tasks [D].
4. **"Learning gets cheaper with an SWM but more expensive with notes" does not survive reconstructing the marginal
   costs (High).** Converting Fig. 6's running means into per-month marginal cost per task [D]:

   | Series | May | Jun | Jul | Aug | Sep | Oct |
   |---|---|---|---|---|---|---|
   | Notes | 8.21 | 12.16 | 13.22 | 10.86 | 11.19 | 11.82 |
   | SWM | 3.14 | 3.72 | 2.29 | 2.51 | 2.32 | 2.08 |
   | Human | 7.68 | 9.58 | 9.66 | 5.96 | 5.44 | 5.16 |

   - Notes cost per task is **flat after June**. Its "rising" running mean is a single step from May to June, which is
     exactly when feedback changes from per-task to monthly [V-AB].
   - All three series rise in June and July, which points to differences in task difficulty between months.
   - Fig. 8's SWM learning spend ($312.19) does not match Fig. 6's ($2.71 × 100 = $271). If Fig. 8's six checkpoints
     are month ends [I, moderate], Fig. 8 implies a running mean of SWM learning cost that **rises** from $2.92 to
     $3.28 through September [D].
5. **The SFT/RL baselines are set up to fail, and even memory notes beat them (High against the "SWM beats
   fine-tuning" claim).**
   - With its own notes, DeepSeek scores 39% (Fig. 1), above its best RL result of 23% and best SFT result of 19%
     (Fig. 8) [V/D].
   - With its own notes, Qwen scores 0%, **below** the untrained Qwen at 4–5% (Fig. 8, cost 0) [V/D]. That points to a
     broken notes harness for Qwen, not a learning result.
   - Rough estimate [I, order of magnitude]: $6,820 of RL buys about 11–34 rollouts per task, starting from a 5%
     success rate. Most GRPO-style groups would then carry zero gradient.
   - SFT/RL get demonstrations or scalar reward. The SWM gets natural-language mentor critiques. Hyperparameters, LoRA
     vs full fine-tuning, and data size are not reported.
6. **The exam baseline is closed-book (High for the "predictive world model" claim).** The without-SWM Opus says "I
   don't have Acme's sales-tax rate history" [V]. The 116 vs 26 result shows the SWM *contains the information*. It
   does not show that a world model beats notes, retrieval over logs, or live access to the environment.
7. **The same team built the benchmark, the new expert phase, the exam, and the method (High).**
   - No dev/test separation is described.
   - There is one learning run, no confidence intervals, and no component ablation.
   - SWM size is never reported, although "compressive vs expansive" is the central mechanism claimed.
   - There is no retention test.
   - The SWM's score on ApprenticeBench's own published metric (cumulative success over the 100 apprentice tasks) is
     not reported.
8. **The external-benchmark claims are weaker than they read (High for OSWorld).**
   - *OSWorld 2.1*:
     - The result uses partial credit, while the OSWorld 2.0 paper's primary metric is binary completion [V-arXiv].
     - It covers an "offline subset" and is compared with "(official)" system-card numbers.
     - The agent explored **each test task's own environment** before being given the task.
     - The SOTA margin over official Opus 5.5 is 0.8 points.
   - *AutomationBench*:
     - It uses 200 of 600 tasks.
     - Baselines score 56–66%, while the paper reports "<10%" for the best frontier models [V-arXiv]. The gap is not
       explained.
     - The comparison is against no learning at all.
   - *ServeLearnBench*: independent, but the SWM's own runs are compared with numbers reported in another paper.

Bottom line: the data is consistent with a **real and probably large cost reduction** from compiling a
frontier model's job experience into executable skills plus structured knowledge. It does **not** support:
- small models learning on the job;
- learning cost falling while notes get more expensive;
- beating fine-tuning in any general sense;
- reliability or "System 1" claims beyond what deterministic macro replay alone would give;
- a predictive world model beyond information possession;
- generalization beyond the apprentice distribution.

---

## 2. Claim register (what is compared with what)

| # | Claim (blog) | Numbers [V] | What is actually compared |
|---|---|---|---|
| C1 | Small model reaches frontier level at about 1/90 the cost | DeepSeek V4.1 Flash with SWM: 86% at $0.143. Opus 5.5 with notes: 88% at $12.29 | DeepSeek executing a shared SWM (very likely Opus-built) vs Opus with its own notes. Learning cost excluded on both sides |
| C2 | SWM lifts every model | Haiku 9%→83% ($3.13→$0.65). Qwen 0%→80% ($5.97→$0.91). DeepSeek 38.75%→86% | Each model's own notes vs the same shared SWM. Haiku and Qwen: 1 try. Opus and DeepSeek: mean of 4 tries |
| C3 | One SWM used by all models | — | One learning run. Builder not stated |
| C4 | pass^4 gap halves | Opus notes 88/78, SWM 91/86. DeepSeek notes 38.75/32, SWM 86/83 | Gap of 10→5 tasks (Opus) and 6.75→3 tasks (DeepSeek), out of 100 |
| C5 | Degrades gracefully at lower thinking effort | Opus SWM 91/88.5/84.25 vs notes 88/80/72. Haiku SWM 83/79/76 vs Opus-notes 61/48/40. DeepSeek SWM 86/82.25/83 vs Opus-notes 66/57/49 | Teacher-matched (Opus's notes). Effort reduced only at execution |
| C6 | Learning gets cheaper (SWM) vs more expensive (notes) | Running mean: SWM 3.14→2.71. Notes 8.21→10.98. Human 7.68→7.21 | One Opus run per condition. Running means over months whose difficulty differs |
| C7 | SWM beats SFT/RL | Qwen: SWM 80% at $312 learning. SFT ≤11% ($127). RL ≤10% ($6,820). DeepSeek: SWM 86%. SFT ≤19%. RL ≤23% | Frontier-built external memory vs a weak model learning parametrically from demos or scalar reward |
| C8 | Predictive exam | Opus 116/150 with SWM vs 26 without. DeepSeek 111 vs 20 | SWM vs closed-book. Per category with/without (each /30): Facts 23/0, States 16/6, Reward 25/9, Reasons 27/10, Software 25/1 |
| C9 | All SWM models beat the best human | Human: 51% at $7.21 | Human apprentice-phase cumulative score vs agents' post-learning expert-phase score |
| C10 | Expert phase requires generalization | "new distribution shifts … challenges unseen" | Size of the shift not quantified. No stratified results |
| C11 | OSWorld 2.1 SOTA | Opus SWM 88.0 vs Opus official 87.2. DeepSeek SWM 84.5 at $0.17 vs Opus official at $8.6 | Offline subset, partial credit, per-task pre-exploration of the test environment |
| C12 | AutomationBench up to +13 points | DeepSeek 64→77. GLM 56→66. Opus 66→75 | 100 learning and 100 test tasks from a 200-task subset. Baseline does no learning |
| C13 | ServeLearnBench: beats the best reported CL method | GLM-5.3 Flash 61.1→77.5. Opus 5: 73.4→82.0 | Own run vs numbers reported in another paper |
| C14 | Compressive SWM vs expansive notes; "recursive self-improvement" | No size data for the SWM | Not measured |

---

## 3. Critique per claim

Severity scale:
- **Critical**: changes the headline conclusion.
- **High**: materially inflates the effect or changes how it should be read.
- **Medium**: plausible bias of a few points.
- **Low**: hygiene.

### C1/C2/C3: "SWM lifts small models to frontier level at about 1/90 the cost"

**Issue 1.1: teacher confound (Critical).**
- Fig. 1's baseline is "each model with memory notes (the notes of its own learning run)" [V].
- The SWM arm is one SWM shared by all models [V].
- So the comparison mixes (a) the representation (SWM vs notes) with (b) the quality of the learner who built the
  memory (probably Opus vs DeepSeek, Haiku or Qwen).
- The blog's own Fig. 5 contains the teacher-matched comparison:

  | Executor | Own notes (Fig. 1) | Opus's notes (Fig. 5, max effort) | Opus-built SWM |
  |---|---|---|---|
  | DeepSeek | 39% at $0.66 | 66% at $0.67 | 86% at $0.143 |
  | Haiku | 9% at $3.13 | 61% at $2.56 | 83% at $0.65 |

- Effect sizes [D]:
  - Representation effect at a fixed teacher: **+20 points** (DeepSeek) and **+22 points** (Haiku).
  - Teacher effect: +27 points (DeepSeek) and +52 points (Haiku).
  - So most of Haiku's 74-point headline gain comes from **whose** memory it uses, not from the SWM.
- Nothing is reported for Qwen with Opus's notes.

**Issue 1.2: "small model reaches frontier" means "small model executes a frontier-built SWM" (Critical for the
interpretation; deployment value can still be real).**
- No experiment has a small model build its own SWM.
- The blog's claim about local hosting ("with only $300 … an open-weight model that can be hosted locally") hides that
  the $300 was very probably spent on a frontier API model. Learning then sends job data off premises.
- Fig. 5 also shows DeepSeek with SWM at **low** effort (83%) ≥ high effort (82.25%) [V].
- Together these suggest that the executor's reasoning contributes little. The SWM may be doing most of the work.

**Issue 1.3: learning cost excluded (High).** Including the $312.19 learning run [D]:

| Condition | Cost/task over 100 expert tasks, incl. learning | Cost/task over 1,000 expert tasks, incl. learning |
|---|---|---|
| DeepSeek with SWM | $3.27 | $0.46 |
| Opus with SWM | $5.93 | — |
| Opus with notes (+ $1,098 notes learning run) | $23.27 | — |

- The headline 86× becomes 7× at 100 tasks and 29× at 1,000.
- The small-vs-large saving within SWM is 1.8× at 100 tasks.
- The blog's "about 1/90" also rounds 85.9× upward [D].

**Issue 1.4: the baseline harness is probably broken for weak models (High).**
- Qwen with its own notes scores 0% at $5.97/task ("keeps trying and wasting tokens") [V]. That is below Qwen with no
  learning (4% empty-SWM harness, 5% SFT/RL harness; Fig. 8, cost 0) [V].
- A learning method that makes a model worse than no learning points to a looping or context failure, not a
  measurement of notes-based learning.
- Haiku at 9% and $3.13 looks similar.

**Issue 1.5: action-space affordance confound (High).**
- SWM skills are "executable programs in a DSL … operations based on the map" [V]. They replay GUI operations with no
  LLM tokens per click.
- In the notes baseline (ApprenticeBench harness: Claude Code plus a curated set of CUA tools [V-AB]), every GUI
  action is an LLM tool call. It is unclear whether the notes agent can script those CUA tools from Bash.
- If it cannot, the cost gap partly measures "may compile macros" vs "may not", not "world model" vs "notes".
- In Fig. 2, by task 2 skills do 14 of 17 steps, and by task 5 all 17 [V]. The cost advantage appears within about 5
  tasks, which fits macro automation.

**Issue 1.6: no stated harness or interface parity (Medium).**
- The blog does not say whether the SWM and notes arms use the same harness, context limit (ApprenticeBench default
  500K), caching policy, or GUI vs API interface.
- In ApprenticeBench, GUI vs API alone changes Fable 5.1's cost 2.6× ($18.23 vs $6.95) [V-AB].
- In May, before much learning, the SWM is already 2.6× cheaper than notes ($3.14 vs $8.21). That is consistent with
  either early skill use or a harness difference [I, cannot distinguish].

**Issue 1.7: statistics (Medium).**
- There is one learning run per condition. The 4 tries are re-executions against a fixed SWM or fixed notes, so
  variance across learning runs is not captured.
- ApprenticeBench's own anecdote shows that variance is large: one Opus 5 run was "corrected by its mentor 17 times and
  failed 16 consecutive tasks"; another run "needed only 3 corrections" [V-AB].
- Wilson 95% CIs at n = 100 [D]:

  | Condition | Success | 95% CI |
  |---|---|---|
  | Opus with notes | 88% | 80–93% |
  | Opus with SWM | 91% | 84–95% |
  | DeepSeek with SWM | 86% | 78–92% |

**Resolving experiments:**
- A full builder × executor matrix: {Opus, DeepSeek, Qwen} building × {Opus, DeepSeek, Qwen} executing, for both SWM
  and notes.
- A no-LLM or tiny-model executor calling the same skills.
- At least 3 independent learning runs per cell.
- Costs reported with amortized learning cost.
- A notes arm that gets the same scriptable action API.

### C4: "SWM halves the pass^4 gap"

- **Small counts (Medium).** The gap changes from 10 to 5 tasks (Opus) and 6.75 to 3 tasks (DeepSeek) out of 100
  [D]. No test is reported. With paired data the difference is a handful of tasks.
- **Ceiling effect (Medium).** The gap pass@1 − pass^k must shrink as pass@1 approaches 1, and it is 0 for a
  consistently wrong deterministic agent. Deterministic macro replay mechanically reduces variance between tries. That
  is *consistency*, not robustness to new situations.
- **Wrong replication unit (High for the reliability interpretation).** All 4 tries reuse one SWM. The reliability
  that matters for deployment is whether a *second apprenticeship* produces an equally good SWM. That was not measured
  (see the Opus 5 anecdote above).
- **Resolving:**
  - Report pass^k itself (78→86 for Opus is the more meaningful number) with paired bootstrap CIs.
  - Repeat learning runs and report the spread of SWM quality.
  - Test robustness under controlled perturbations (UI relabelling, field reordering, a vendor contact change).

### C5: "SWM reduces the need for thinking" (System 2 → System 1)

- **The teacher's reasoning is compiled into the SWM (High for the interpretation, not for the data).**
  - Thinking effort is reduced only for the *executor*. The SWM was built once, presumably at maximum effort.
  - The thinking was not removed; it was spent during learning and stored.
  - The cost comparison across effort levels should therefore add the amortized learning cost.
- **What the blog does well:** the notes arm in Fig. 5 uses Opus's notes for every executor, so the teacher is
  matched. The SWM degrades less: DeepSeek loses 3 points from max to low vs 17 points for notes [D]. This is the
  cleanest piece of evidence in the post.
- **Alternative explanation (Medium).** Long Markdown notes need reasoning tokens to read and apply. Programs do not.
  A *consolidated, bounded* notes file might degrade as gracefully. This is untested.
- **Noise.** DeepSeek scores 83% at low effort and 82.25% at high effort, so differences of about 4 points are noise.
- **Resolving:**
  - Run the effort sweep with a consolidated-notes baseline and with an SWM whose skills are rendered as Markdown
    instead of code.
  - Report the effort sweep for an SWM *built* at low effort.

### C6: "Learning gets cheaper (SWM) but more expensive (notes)" (Fig. 6)

- **A running mean is the wrong statistic (High).** Recovering marginal monthly cost per task from the running means
  [D]:

  | Series | May | Jun | Jul | Aug | Sep | Oct |
  |---|---|---|---|---|---|---|
  | Notes | 8.21 | 12.16 | 13.22 | 10.86 | 11.19 | 11.82 |
  | SWM | 3.14 | 3.72 | 2.29 | 2.51 | 2.32 | 2.08 |
  | Human | 7.68 | 9.58 | 9.66 | 5.96 | 5.44 | 5.16 |

  - After June, notes cost per task is flat or slightly falling. It does not grow as notes accumulate.
  - The "rising" running mean comes entirely from May being cheap.
- **Feedback-regime and difficulty confound (High).**
  - May is the only month with per-task feedback. Monthly feedback starts in June [V-AB].
  - All three series, including the human, rise in June and July. The months differ in task mix, because the benchmark
    deliberately stratifies challenge types [V-AB].
  - So the time course mixes learning with task difficulty.
- **Accounting inconsistency (Medium).**
  - Fig. 8's SWM learning checkpoints ($67.04, 116.59, 162.27, 221.58, 275.86, 312.19) do not match Fig. 6's
    cumulative totals ($72.22, 128.06, 160.16, 202.86, 237.72, 271.00). The difference reaches $41.19 [D].
  - If Fig. 8's six checkpoints are month ends [I, moderate: 6 checkpoints for 6 months], Fig. 8 implies a marginal
    SWM learning cost of 2.92, 3.30, 3.26, 3.49, 3.62, 2.27 per task. That is rising until October.
  - Either the two figures come from different runs, or Fig. 6 leaves out some cost (offline study of the historical
    bills, consolidation). Either way, the "falling learning cost" depends on what is counted.
- **The cost level difference is real but is not a "compressive vs expansive" trend.** The SWM is about 3–5× cheaper
  in every month, most simply explained by skill execution (see 1.5).
- **Resolving:**
  - Plot marginal (per-task or per-month) cost with bootstrap bands over several learning runs.
  - Hold task difficulty fixed by interleaving a fixed probe set of tasks of known difficulty.
  - Ledger every cost (exploration, consolidation, skill testing, offline study).
  - Compare with a consolidated-notes baseline.

### C7: "SWM beats SFT and RL by a wide margin" (Fig. 8)

- **Baseline set up to fail (High).**
  - DeepSeek with its own notes (39%) beats DeepSeek's best RL (23%) and SFT (19%) [V/D].
  - Qwen's first SFT checkpoint barely moves (5→6%), and DeepSeek's *drops* (16→9%) [V].
  - Nothing is reported about the number of trajectories, whose trajectories they are (human? Opus?), epochs, learning
    rate, LoRA vs full fine-tuning, context length used in training, RL algorithm, reward definition, group size, or
    KL penalty.
  - The order-of-magnitude RL estimate [I] uses Qwen's own cost per task in Fig. 8 ($3.7–5) as the price of a rollout:
    $6,820 buys about 1,100–3,400 rollouts, i.e. 11–34 per task. At a 5% base rate, an 8-sample group has nonzero
    advantage about 34% of the time even under homogeneous difficulty. With realistic heterogeneity (most tasks at 0%),
    most groups carry no gradient. An RL failure is therefore expected and says little about RL.
- **Mismatched information channels (High).**
  - The SWM learns from natural-language mentor critiques, e.g. "Cost-code 22620 incorrect on 'condensate lines to the
    exterior'" [V-AB].
  - SFT sees demonstrations only. RL presumably sees a scalar pass/fail.
  - Company-specific facts (tax rate by invoice date, cost-code conventions) must be stored in weights from about 100
    trajectories. Knowledge injection by fine-tuning is known to be weak without many paraphrases (e.g. Ovadia et al.
    2023, "Fine-tuning or retrieval?"; Allen-Zhu & Li, "Physics of LMs 3.1") [background knowledge, not verified here].
  - The comparison is really **parametric vs external memory for few-shot facts**, which external memory is expected to
    win.
- **Teacher asymmetry (High).** The SWM spend is (very probably) frontier-model tokens, i.e. distillation. RL uses only
  Qwen's own rollouts. If the SFT demonstrations came from a frontier model, their generation cost is excluded [V:
  "upfront costs … omitted"]. Note this omission *favours* SFT and RL, so it is conservative for the SWM.
- **Non-complementary design (Medium).** "SFT/RL **plus** notes or SWM" was not tested. In practice the two are
  complementary.
- **Resolving:**
  - Build the parametric baseline to succeed: SFT on the *same knowledge* the SWM holds (its knowledge text and skill
    traces), with augmentation; SFT followed by RL; RL with dense rewards from the critiques; a reported
    hyperparameter sweep.
  - Add arms for SFT/RL plus notes and for an SWM built by Qwen itself.
  - Put matched *experience* (tasks seen) on the x-axis, not only dollars.

### C8: "Predictive exam: 116/150 with SWM vs 26/150 without"

- **Closed-book baseline (High).**
  - The without-SWM answer says "I can't state the three rates because I don't have Acme's sales-tax rate history" [V].
  - So the baseline had no notes, no logs, and no environment access.
  - Fair baselines: Opus with **its own memory notes** (which exist, Fig. 1); Opus with retrieval over raw apprentice
    trajectories; Opus with read-only live access to Odoo and the history, at a matched token budget.
- **Designer-written, unblinded, unstratified (High).**
  - The questions were "written by the designers of ApprenticeBench" [V]. The same organization designed the SWM.
  - The five categories (Facts, States, Reward, Reasons, Software) mirror the SWM's own components (business
    knowledge, how work is judged, map).
  - "Many are about situations that the agents never encountered", but no score is given for that subset.
  - The sample answers cite stored episodes ("matches tasks 23 and 69", "done on PO 120 in task 72", "the June review
    confirmed") [V], so many answers are episodic recall.
- **It tests fidelity to a simulator (Medium, external validity).**
  - Answers were "verified in live sessions" [V], i.e. in the simulator.
  - The "States" questions ask what scripted counterparts will do, and ApprenticeBench's counterparts are scripted:
    agents call them "stubs" and "canned" [V-AB]; the vendor "only gives an update when the agent successfully points
    out a specific issue" [V-AB].
  - Modelling scripted non-player characters is easier than modelling real colleagues.
- **Positive evidence (fair note).** The Facts answer handles **dated, superseded rates** correctly (9.5%, then 8.5%
  per the 2026-06-22 notice, then 9.125% per the 2026-09-01 notice) [V]. That is evidence of versioned,
  non-destructive knowledge updates.
- **Resolving:**
  - An exam written before the SWM exists, by people blinded to it.
  - Report "encountered" vs "novel" questions separately.
  - Use the four baselines above.
  - Include questions about real counterfactuals that were never shown.

### C9: "All SWM models beat the best human tester at lower cost"

- **Different phases (High).** The human's 51% is the **cumulative apprentice-phase** score, which includes the novice
  period. Agents are scored in the post-learning expert phase. "No human ran the expert phase" [V].
- **The human's cost includes learning (Medium).** Human cost per task covers "her minutes on the entire 100 task flow"
  at $26.39/h [V-AB]. Agents' expert cost excludes learning. The human's marginal cost had already fallen to about
  $5.2–6.0/task in August–October [D].
- **Weak reference (Medium).** Two testers with accounting knowledge, n = 2, with one construction-accounting
  background [V-AB]. They are not experienced construction AP clerks (the validators, who had 30+ years of combined
  experience, did not run the tasks).
- **Resolving:** a human expert-phase run, or at least the human's October-only success rate, with cost from the same
  phase.

### C10: "The expert phase requires generalization, not memorization"

- **The shift is unquantified (High).**
  - No share of expert tasks needing unseen mechanisms is given. No per-stratum results are given, although
    ApprenticeBench itself reported such stratifications ("copying vs inferring" cost codes; learning categories)
    [V-AB].
  - Opus with plain notes already scores 88% [V]. That ceiling suggests most expert tasks can be solved with
    apprentice-phase knowledge.
  - (Fig. 3's schematic marks 4 of 16 glyphs as "shifted". That is decoration, not data.)
- **Was the SWM frozen? (Medium).** It is not stated whether the SWM, or the notes, kept updating in the expert phase
  from environment signals (channel announcements, vendor mail). That affects whether the expert phase is "pure
  evaluation" [V] and what it costs.
- **Test-set reuse during development (High).** The expert phase was built by the same team "for this evaluation",
  apparently with no separate dev split. If the method, prompts or DSL were iterated while looking at expert-phase
  results, 86–91% is optimistically biased.
  - Fig. 8 shows a large jump at the **final** checkpoint: DeepSeek 69→86 and Qwen 70→80 from the last $36 of learning
    (16 October tasks).
  - That jump is compatible with (a) noise, (b) recency effects (October policies are the ones in force in November),
    or (c) checkpoint selection [I, cannot distinguish].
- **Resolving:**
  - Publish the share of expert tasks that need unseen rules or workflows, and results per stratum (seen / new
    combination / unseen).
  - Show the full per-task learning curve and evaluate several checkpoints after October.
  - State whether expert-phase data were used in development.

### C11: OSWorld 2.1 "new state of the art"

- **Metric choice (High).** The SWM blog reports "Score (partial credit)" [V]. The OSWorld 2.0 paper names binary
  completion at 500 steps as its **primary** metric [V-arXiv].
- **Subset vs official numbers (High).**
  - SWM numbers are on an "offline subset" [V]. The Opus 5.5 and Haiku 5.5 baselines are labelled "(official)" [V],
    i.e. from Anthropic's system cards, presumably on the full set and possibly with a different harness.
  - The SOTA margin is 88.0 vs 87.2, i.e. **0.8 points** [V]. OSWorld 2.0 has 108 tasks [V-arXiv], so the subset is at
    most that and probably much smaller. CIs are around ±10 points.
- **Pre-exploration of the test environment (High).**
  - "Agents explore each task's desktop environment without being told the task" [V].
  - OSWorld 2.0's stated challenges include "implicit-state inference" and recovering "hidden state" [V-arXiv].
    Exploring the exact initial state of the test task beforehand directly reduces the difficulty the benchmark is
    meant to measure.
  - "We did not use any task-specific information" [V] is questionable, because the environment state *is*
    task-specific.
  - Unknown: whether the environment was reset after exploration, which model explored, and whether exploration cost is
    in the $0.17/task.
- **Not independent.** NeoCognition-affiliated authors are on OSWorld 2.0 [V-arXiv].
- **Resolving:**
  - Report binary completion on the full benchmark.
  - Run baselines on the same subset with the same harness.
  - Give baselines an equal pre-task exploration budget, or explore in a *different* task's environment.
  - Include exploration cost.

### C12: AutomationBench "+13 points"

- **Subset (Medium).** 200 of 600 public tasks; the sampling method is not stated [V].
- **Unexplained baseline level (High).** Baselines score 56–66% [V], while the paper says the best frontier models
  score "below 10%" [V-arXiv]. Either models improved enormously between April and December, or the subset is easier,
  or scoring differs. In any case the subset may not represent the benchmark.
- **Comparison is against no learning (High).** The baseline has no memory and no learning [I: labelled "Baseline"].
  The SWM learned from 100 tasks, presumably with programmatic end-state grading as feedback. That is verifiable
  feedback, which the blog disclaims only for OSWorld.
- **What the gain likely is.** AutomationBench centres on "autonomous API discovery" [V-arXiv]. A map learned from 100
  tasks over the same 47 tools is a learned API reference.
- **Resolving:**
  - Compare against a notes or AWM/ASI-style learner given the same 100 tasks and the same feedback.
  - Compare against a baseline given API docs.
  - Use the full 600 tasks or a published random split. Report paired CIs.

### C13: ServeLearnBench "beats the best reported CL method"

- Independent benchmark [V-arXiv].
- The comparison is the authors' own run vs numbers from the ServeLearnBench paper. Implementation, prompts and run
  dates differ. The paper ran 252 learning runs; the SWM's run count is not stated (Medium).
- The ServeLearnBench paper reports that "continual adaptation is costly and can degrade already-correct behavior"
  [V-arXiv]. The SWM blog reports no measure of such degradation (retention).
- Cost "per test request" excludes learning cost [I].
- **Resolving:** re-run the strongest reported harness alongside the SWM in one codebase with equal models, effort
  and budget; report degradation on already-correct behaviour.

### C14: "Compressive vs expansive", "recursive self-improvement"

- **The central mechanism is never measured (High).**
  - ApprenticeBench reported note sizes (e.g. Fable 5.1: 192,000 words in 122 files) [V-AB].
  - The SWM blog gives **no SWM size**: tokens, files, lines of code, or context tokens loaded per task.
  - "Compressive" is therefore asserted, not shown.
- **Over-reach (Low/Medium).** Lower cost per task through skill reuse is amortization, which any macro library shows.
  Calling it "recursive self-improvement" overstates it.
- **Resolving:** report SWM size and context tokens loaded per task over time, next to notes and next to *consolidated*
  notes.

---

## 4. Cross-cutting issues

### 4.1 Benchmark leakage and researcher degrees of freedom (High)

1. One organization built ApprenticeBench, the new expert phase ("We extended the benchmark"), the exam, and the
   method. No pre-registration and no dev/test split are reported.
2. **Designer knowledge can shape the method's inductive bias.**
   - The SWM's three parts (map; business knowledge including "how its work is judged"; skills) line up closely with
     ApprenticeBench's designed challenges: offline learning from history, online learning from the mentor, and
     computer use [V-AB].
   - Prompts or DSL primitives (exception handling, approval routing, close periods) may encode what the designers
     know the generator contains. With no published prompts, this cannot be checked.
3. **"The SWM reads the environment" in a closed world.**
   - ApprenticeBench's validators "verified that each of the 100 tasks can be solved by a general AP professional as
     long as he or she studies the company-specific materials that are available to the agent" [V-AB]. All needed
     information is in the environment by construction.
   - A systematic extractor (map plus knowledge base) is then favoured over ad hoc notes by design. Real jobs have
     information outside the system.
4. **Scripted counterparts and a byte-exact grader** ("when compared byte for byte, it fails"; fixed sign-off order)
   [V-AB]. Learning "how work is judged" means modelling a fixed rubric script. In the expert phase there is no
   feedback, so any mis-modelled grader rule cannot be corrected, and grader-specific idiosyncrasies are rewarded.

### 4.2 Feedback and resource parity

| Arm | History bills | Mentor NL feedback | Extra exploration | Resettable sandbox | Teacher model | Learning cost counted in per-task cost |
|---|---|---|---|---|---|---|
| Notes (Fig. 1) | yes [V-AB] | yes (per-task in May, monthly after) | not stated | no | the executor itself | no |
| Notes (Fig. 5) | yes | yes | not stated | no | Opus | no |
| SWM | presumably yes | presumably yes | **unknown**: mapping "how each button responds" requires pressing buttons. Was it done live or in a copy? | blog says not needed. **Unverified** for skill testing | Opus (inferred) | no |
| SFT | ? | no (demonstrations only) | — | — | unknown source of demonstrations | curation excluded |
| RL | ? | no (presumably scalar) | — | **yes** ("perfect") | none | sandbox build excluded |

### 4.3 Is the benchmark repetitive enough that "skills do the work"? (Medium for external validity)

- In Fig. 2, task 5 is 17 skill runs and 0 own actions [V].
- Accounts payable bill processing has one procedural template with varied content. The SWM's cost lever scales with
  procedural repetitiveness. The decision content (codes, rates, approvals) sits in "knowledge".
- No result is shown on a low-repetition job. OSWorld is heterogeneous, but there the gain comes with per-task
  pre-exploration.
- **Resolving:** report a repetitiveness index per benchmark, and the SWM advantage as a function of it.

### 4.4 Statistics and reporting (Medium, across all claims)

- n = 100 test tasks.
- One learning run per arm.
- Single tries for Haiku and Qwen.
- No CIs and no paired tests.
- No component ablations (map / knowledge / skills).
- The same model has different zero-learning baselines depending on the harness: Qwen 4% (empty-SWM harness) vs 5%
  (SFT/RL base); DeepSeek 19% vs 16% [V]. That is a harness effect of a few points. Separately, own notes take
  DeepSeek to 39% but Qwen *down* to 0%.
- With n = 100 and p ≈ 0.75, the minimum detectable difference at 80% power is about 17 points unpaired and about 9–13
  points paired [D].

### 4.5 Cost accounting completeness

| Cost component | In the headline per-task cost? |
|---|---|
| Expert-phase execution tokens at list price | yes [V] |
| SWM learning run ($312.19) | **no** [V] |
| Offline study of historical bills | unclear. The Fig. 6/Fig. 8 gap of $41 may be this [I] |
| Consolidation and skill verification calls | unclear |
| Exploration (OSWorld) | unclear |
| Notes learning run (Opus: about $1,098) | no |
| SFT demonstration curation, RL sandbox build | no [V]. This favours SFT/RL |
| Cost of errors during the apprenticeship (real failures on a live job) | no. The SWM's apprentice-phase success rate is never reported |
| Price basis (cache discounts, provider for Qwen) | "list prices", details unstated |

### 4.6 Retention (High: claimed implicitly, never tested)

- The only retention-like evidence is that knowledge from the apprenticeship is used up to 5 in-world months later,
  plus the versioned tax rates in the exam.
- Not tested:
  - backward transfer (re-testing old task types after policy changes);
  - interference when the SWM is extended to a second job or environment;
  - degradation of already-correct behaviour, the failure mode ServeLearnBench documents [V-arXiv].

---

## 5. Where the blog is conservative or better than its headline (fairness)

- Fig. 5 uses **Opus's** notes for all executors. On that teacher-matched basis the SWM still gives about +20 points and
  a 4.7× cost cut for DeepSeek, and degrades less as effort drops. This is the most credible evidence in the post.
- Opus with SWM vs Opus with notes (same builder and executor): a 4.4× cut in execution cost with no loss of accuracy.
- Excluding the costs of SFT demonstrations and the RL sandbox favours the baselines.
- The exam answers show date-scoped, superseded-but-retained rules. That is positive evidence for non-destructive
  updating.
- ServeLearnBench and AutomationBench are independent benchmarks.

---

## 6. Controls our reproduction MUST include

Constraints from `BUDGET.md`: DeepSeek ≤ $20, OpenRouter ≤ $6, Vast GPU ≤ $8, no local GPU. The design below is
sized for that budget. Each control names the issue it closes.

**R1. Builder × executor matrix** (closes 1.1, 1.2, C5)
- Builders: {strong = DeepSeek V4 Pro, weak = DeepSeek V4.1 Flash, small = an open model through OpenRouter, none}.
- Executors: {strong, weak, small, *no-LLM dispatcher*}.
- Apply this to **both** SWM and notes.
- Minimum cells:
  - weak builds and weak executes (self-learning: the claim the blog never tests);
  - strong builds and weak executes;
  - weak builds and strong executes;
  - strong builds and strong executes;
  - strong-built SWM with a no-LLM / small executor, to bound how much the executor contributes.
- The headline representation effect is reported **only at a fixed builder**.

**R2. Matched feedback**
- SWM and notes arms get an identical observation and feedback stream. Log a content hash of every feedback event per
  arm and check they are equal.
- Add a 2×2 of feedback type (NL critique vs scalar pass/fail) × learner (SWM vs notes), to measure how much of the
  gain needs NL critiques.

**R3. Matched experience and matched spend, reported separately**
- Learning curves against (a) number of learning tasks experienced and (b) cumulative learning dollars.
- Notes get the same LLM-call budget for reflection and consolidation as the SWM gets for consolidation.

**R4. A notes baseline that is not a straw man.** The SWM must beat the strongest of these, not the weakest:
- (a) raw append-only notes (ApprenticeBench style);
- (b) notes with **periodic consolidation** into a bounded-size handbook, with conflicts resolved and dated, at the same
  call budget as the SWM;
- (c) notes plus **executable scripts / skills** against the same action API (SkillWeaver/ASI-style, no map or
  knowledge schema);
- (d) episodic retrieval over raw trajectories.
- Each baseline is checked for harness pathologies: a baseline that scores below no learning (as Qwen does in the blog)
  is debugged before it is reported.

**R5. Component ablations**
- SWM without map; SWM without knowledge; SWM with skills as Markdown instead of code; SWM without pre/postconditions.

**R6. Action-space and harness parity**
- Same base harness, context limit, caching policy, frozen price table, and interface (GUI or API) in all arms.
- Any affordance one arm gets (scriptable actions) is given to all, or the difference is reported as a separate factor.

**R7. Learning cost included and fully ledgered**
- Every call is tagged with its purpose: {task, offline study, exploration, consolidation, skill test, exam}.
- Headline cost per task = execution + amortized learning, at n_test ∈ {100, 1,000}, plus the break-even n against each
  baseline.
- Running means are never the only cost view: always show marginal cost per task with bootstrap bands.

**R8. Exploration parity and side effects**
- Count environment interactions by purpose.
- Exploration happens only in the learning environment, never in a test task's initial state. If exploration is
  allowed, every arm gets the same budget.
- Reset after exploration, verified by a state hash.
- Any skill testing must happen in the live (non-resettable) environment, or be counted as sandbox use.

**R9. Held-out mechanism combinations, with a sealed split**
- Before any method development, freeze a test set stratified into:
  - (i) mechanisms seen in learning;
  - (ii) **new combinations** of seen mechanisms;
  - (iii) **unseen mechanisms**.
- Use a separate dev set for development. The test set is touched once.
- Candidate sources:
  - ServeLearnBench's evolving windows (later windows as test);
  - Crucible's held-out generators (`/home/user/agentrs/crucible/src/crucible/worldgen/generator.py`, which documents
    "held-out generators, not just held-out seeds" at line 11);
  - a random AutomationBench split published with the seed.
- Report each stratum separately. "Generalization" is claimed only from (ii) and (iii).

**R10. Retention and backward-transfer tests**
- After phase A, then phase B (policy changes plus new mechanisms), re-test on:
  - phase-A task types whose rules are still valid (BWT on valid rules);
  - task types whose rules were superseded (must apply the new rule, correctly dated);
  - phase-A types after learning a *second environment* (cross-environment interference).
- Also measure degradation of tasks that were already correct (the ServeLearnBench failure mode).

**R11. Replication at the learning level**
- At least 3 independent learning runs per main arm (different seeds and task orders where the benchmark allows), plus
  at least 2 test tries.
- Paired tests per task, bootstrap over tasks and runs, and the variance between runs.
- If the budget forces n < 100, state the minimum detectable effect up front (about 17 points unpaired at n = 100).

**R12. Reliability measured properly**
- pass^k for k = 1..4 with CIs, compared at matched pass@1.
- Robustness under controlled perturbations: renamed UI fields, reordered forms, contact changes, shifted dates.

**R13. Measure compression directly**
- SWM and notes size over time (tokens, files, lines of code).
- Context tokens loaded per task.
- Share of steps executed by skills.
- Number of revisions and deletions (consolidation actually happening).

**R14. Prediction exam with fair baselines**
- Questions written before the SWM exists, by someone not building it, stored with a hash.
- Stratified into encountered vs novel.
- Answered by: closed-book; notes; retrieval over trajectories; read-only live environment access at matched token
  budget; SWM.

**R15. Repetitiveness control**
- Compute a procedural-repetitiveness index per environment, e.g. compression ratio of the abstract action-type
  sequences across tasks, and skill coverage.
- Include at least one low-repetition environment.
- Report the SWM advantage against the index.

**R16. Parametric baselines: only if done properly, otherwise no claim**
- With ≤ $8 of GPU we cannot run a fair 27B SFT/RL baseline. We therefore make **no comparative claim about SFT/RL**.
- If attempted on a small model: LoRA SFT on (a) trajectories and (b) the SWM's own knowledge text with paraphrase
  augmentation; a reported hyperparameter sweep; an SFT + SWM arm.

**R17. Human comparison**
- None, unless a human runs the same phase. Never compare a learner's cumulative score with an agent's post-learning
  score.

**R18. Reporting hygiene**
- Publish prompts, DSL, SWM snapshots per checkpoint, the cost ledger, and per-task outcomes.
- Every figure is generated from `results/`.
- Every claim carries its CI and its cell of the builder/executor matrix.

---

## 7. Pre-registered falsification criteria

Fix these before any controlled run, and record them in `LEDGER.md` with the date.

Common rules:
- "Test" means the sealed test split (R9).
- Differences are paired per task, with 95% bootstrap CIs over tasks × learning runs (R11).
- "Notes*" means the **strongest** of R4(a–d) at a matched learning budget.

Primary criteria (any one failing counts against the core idea):

| ID | Claim tested | Falsified if |
|---|---|---|
| **F1** | SWM representation beats notes (teacher fixed) | With builder = executor = DeepSeek V4.1 Flash, matched feedback and matched learning budget: SWM test success − Notes* success **< +5 points or its CI includes 0**, **and** SWM execution cost is not ≤ 0.5× Notes*' cost |
| **F2** | Small models *learn* to frontier level | A weak-built, weak-executed SWM recovers **< 50%** of the gain (over no learning) that a strong-built SWM gives the same weak executor. Then "small model reaches frontier" is a teacher/distillation effect only |
| **F3** | Cost advantage survives full accounting | Total cost including all learning, exploration and consolidation, at n_test = 100, is **not lower** than Notes* with the same model, **or** the break-even n_test exceeds 1,000 |
| **F4** | Generalization rather than memorization or automation | On unseen mechanisms (R9-iii), SWM − Notes* is **≤ 0**, or **< ½** of the advantage on seen mechanisms (R9-i). Also fails if SWM on new combinations (R9-ii) is not above Notes* |
| **F5** | Retention | After phase B, SWM accuracy on still-valid phase-A tasks drops by **> 10 points** (BWT < −0.10), **or** drops more than Notes*, **or** SWM applies a superseded rule on **> 20%** of superseded-rule probes |

Secondary criteria (each falsifies its specific sub-claim):

| ID | Sub-claim | Falsified if |
|---|---|---|
| **F6** | Learning gets cheaper | SWM's marginal learning cost per task in the last third of learning is not ≥ 15% below the first third (CI excludes 0), measured on difficulty-matched probe tasks. "Notes get more expensive" is falsified separately if notes' marginal cost does not rise (CI) |
| **F7** | Compression | SWM size grows at ≥ 0.5× the rate of raw notes, **or** context tokens loaded per task are not lower than consolidated notes (R4b) |
| **F8** | Executable skills are the active ingredient | SWM with Markdown skills is within 3 points in success and within 1.5× in cost of the full SWM. Then executability is not the driver. If instead notes + scripts (R4c) matches the full SWM within 3 points and 1.5×, then the map and knowledge structure add nothing beyond known skill induction |
| **F9** | Reliability | At matched pass@1 (±3 points), SWM pass^4 is not higher than Notes*', **or** the SWM's accuracy drop under perturbations (R12) is larger than Notes*' |
| **F10** | Less thinking needed | Builder fixed: the SWM's drop from high to low effort is not ≥ 5 points smaller than Notes*' drop |
| **F11** | Predictive world model | On novel exam questions, SWM accuracy is not ≥ 10 points above the best of {notes, retrieval over trajectories, read-only live access} at matched token budget |
| **F12** | Reproducibility | The between-run SD of test success (over ≥ 3 learning runs) exceeds the SWM − Notes* difference. In that case no single-run comparison, ours or theirs, is interpretable |

Decision rule:
- The SWM idea is **supported** in our setting only if F1–F5 all pass.
- It is **partially supported, as a cost-only / distillation result**, if F1 passes only on cost and F2 fails. That
  outcome would match the most conservative reading of the blog's own data.
- Every result is reported, including failures (`EXPERIMENTS.md` rule).

---

## 8. Questions that would settle issues without new experiments (for NeoCognition, if contact is ever possible)

1. Which model, at what effort, built the shared SWM? Is the Fig. 6 SWM run the same run as the Fig. 8 SWM run? What
   explains the $41 difference?
2. Do the SWM and notes arms use the same harness, interface (GUI or API), context limit and caching? Can notes agents
   script their actions?
3. Was the SWM (or the notes) updated during the expert phase?
4. Was the expert phase, or the exam, used while developing the method?
5. What fraction of expert tasks need unseen rules or workflows? What are the results per stratum?
6. Did map building or skill testing use a resettable copy of Odoo?
7. SFT/RL: source and number of trajectories, LoRA vs full fine-tuning, hyperparameters, reward, rollouts per task.
8. What is the SWM's size over time, and its cumulative success in the apprentice phase (ApprenticeBench's own metric)?
9. OSWorld: subset definition, binary-completion scores, whether the environment was reset after exploration, and
   exploration cost. AutomationBench: how the 200 tasks were selected, and why baselines are far above the paper's
   "<10%".

---

## 9. Recommendations for our architecture and evaluation (graded)

- **Verified** (from the blog's own figure data):
  - The headline compares mismatched teachers.
  - Learning cost is excluded from cost per task.
  - The exam baseline is closed-book.
  - The notes baseline for Qwen falls below no learning.
  - Teacher-matched data (Fig. 5) still shows about +20 points and a 4.7× cost cut for DeepSeek.
  - Our evaluation must be built around R1, R4 and R7.
- **Strongly supported**:
  - The shared SWM was built by Opus 5.5.
  - Most of the cost advantage comes from executing compiled skills (macro replay) rather than from "world modelling"
    as such. R4c and R5 are the decisive controls.
- **Inferred**:
  - The SFT/RL baselines were starved of signal.
  - The OSWorld gain depends on pre-exploring the test environment.
  - The final-checkpoint jump in Fig. 8 may reflect recency or selection.
  - Each needs the experiments listed above.
- **Original to us**:
  - The falsification criteria F1–F12.
  - The repetitiveness control (R15).
  - Grading the claim "supported" vs "distillation / cost-only".

Files: this report, plus the small extracts in `raw/G/`: `SOURCES.txt`,
`blog_continual_learning_text_and_figure_data.txt`, `apprenticebench_blog_prose.txt`, `arxiv_metadata.txt` and
`derived_numbers.txt`.
