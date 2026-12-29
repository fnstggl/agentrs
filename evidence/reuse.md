# Reusing operations through the Python investigator

From the repo root with Python 3.12, CPU PyTorch 2.8.0 and NumPy 2.3.5:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evidence/test_assembly.py -v
python evidence/test_plastic.py -v
python evidence/assembly_study.py transfer_assembly
python evidence/compose_study.py mixed
```

Use a clean destination prefix. The first experiment emits a JSON summary
and JSONL blocks, archived as transfer_assembly.json and reuse_0..2.jsonl
(four lines per file in original order). The second emits one file per
training history plus a summary. The two tests have 4 and 5 cases.
The assembly path was run before adding the optional conditional piece
and mixed dispatch. Neither hook is active for an ordinary Bank and Policy.
These are separate research experiments on the evidence branch. No
registered worker packet is used. No human examples or external teachers.

## Procedure

An anonymous observation is a real vector and a scalar response. The
learner knows the input dimension and possible grammar, but no roles.
Task boundaries and grouping by common primitive during practice are
supplied. The investigator fits a shared two-input unit under unknown
permutations with no repeated inputs. Short graphs are folds on two or
three columns. The unit is a learned polynomial phase with a saturating or
periodic output. The caller learns both, including sign and argument
order alternatives. At each step of Adam the objective is the annealed
soft minimum of affine-refit errors over all candidate wirings. Candidate
fits use a tiny slope penalty. The two-leaf phase costs 160 steps over
12 starts. Refinement of six alternatives uses 160 steps with longer
graphs. Each step samples three tasks. Training uses all 32 rows per task.
Final selection in assembly_study uses the fitted training objective.

Deployment uses research_episode, which considers up to four leaves
on six inputs. A bank of two functions means 1,020 hypotheses. The
posterior proxy is proportional to exp(-penalized SSE / temperature)
with temperature scaled from best residual and sample size. A buyer
chooses an unused offer of high posterior disagreement. It commits to
a forecast before seeing its value. The final program contains weights
and selected input order. deploy refits slope and bias from scratch with
a .03 slope penalty. This discards the readout and preserves the learned
operation. It does not retrain the operation from random weights.
Disagreement, posterior scoring, search and retention are hand-designed.

## First integrated panel

Each of 12 independent histories has 16 old tasks, then 16 new tasks
or four new tasks repeated four times at the same optimizer budget and
matched starts. Each task has 32 observations. The new fit starts from
the same randomness as its replay control. The old bank is frozen. This
is a comparison of datasets at equal training effort, not a fork after
four optimizer checkpoints. A new slot is allocated by the experimenter.
The input data do not tell the agent which slot to use on any recipient.
Return, shift and alien each have six fresh test recipients per history.
The first two use familiar primitives with unfamiliar longer applications.
Alien is an unpracticed piecewise operation. Eight rows are given, 24 of
48 offers may be bought, and 96 untouched queries measure squared error.

At 32 rows on shift, new reaches .001120 vs .024112 for replay. The
paired 95% bootstrap interval over 12 training histories for the advantage
is [.000235,.066006]. One replay optimization failure accounts for about
89% of the mean improvement. At eight rows new already achieves .001430.
Replay catches up by .072592 more than new from 8 to 32. No evidence for
a superior update from the same predictions here. Locking the initial
graph has zero measured cost on shift. The old and new operations can
coexist on this panel. On return, keeping both reaches .001013 vs .510604
if overwritten. This is addressable storage with an explicit task break.

On alien problems the two-operation bank reaches .432504 vs .417263 for
old alone, and the paired loss of crossing selection feedback is .004275
[-.035234,.043045]. Correct roles 7 of 72 at 32. This is a serious failure
of transfer. It motivates the separate conditional-instruction study.
Do not compare scores across its changed tasks as an ablation.

The process CPU times in transfer_assembly.json total about 72 seconds
including generation, practice and evaluation arms, excluding imports,
testing and analysis. In the per-row cost field trial times cover the
episode, excluding grading. Forced replay uses the active arm's rows.
Independent replay buys its own. All conventional and engineered controls
must be distinguished from the equal training budget comparison. No
all-in efficiency or recursive improvement claim follows.
