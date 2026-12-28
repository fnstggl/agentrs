# AgentRS | Continual scientific discovery

Start with [the implementation ladder](ROADMAP.md). This branch contains a
small diagnostic of learning across experiments. Engineering is one test of
transfer. No engineering task provided the training labels. The code here does
not replace the production researcher, change any registered campaign, or
implement recursive self-improvement.

## What the experiment found

On one synthetic family, carrying observations forward reduced mean squared
error by 34% when the relationship persisted. It increased error by 71% when
the relationship reversed. A separately fitted experiment chooser blind to
source responses achieved nearly the same favorable result. The best next
test is whether one well-chosen observation can tell the learner to reuse,
revise or abandon its memory. See G05 to G08 after the current R45 test.

### 1. Can it learn from more previous investigations?

[science.py](science.py) generates response surfaces with random coordinates
and hidden coefficients. Three practice families implement saturation, product
and curvature. Two held-out forms switch mechanisms and combine waves. A third
is independent noise. This is a small shared generator with mathematical
overlap between families. Never count 2,048 draws as 2,048 laws.

A ridge update starts from scratch inside a problem. A shared neural correction
learns from scratch across problems to turn residuals and relations between
settings into changes in predictions. Its output starts at zero. Training uses
a random support and 24 other settings, one gradient update per problem. Across
tasks only parameters and training moments persist. No reusable program gets
invented. We supplied the representation, update backbone, objective and
decision rule. This is a test of one mechanism of meta-learning.

[study.py](study.py) compares nested prior experience with a fixed eight-probe
start and up to 24 extra choices from 64 settings. Predict 16 additional
held-out settings. The hand-coded decision minimizes predicted outcome minus
a weighted uncertainty. Regret is the gap to the best of the 64 normalized by
their response standard deviation. Both smaller regret and smaller error are
better. The means below use 16 recipients per family and four training seeds
sharing those recipients. Zero practice is a strong ridge baseline.

| Previous problems | Switch regret at 32 | Wave regret at 32 | Switch MSE at 32 | Wave MSE at 32 |
|---:|---:|---:|---:|---:|
| 0 | .058 | .108 | .959 | .970 |
| 32 | .107 | .074 | .996 | .997 |
| 128 | .075 | .072 | .912 | .989 |
| 512 | .091 | .073 | .951 | .990 |
| 2,048 | .090 | .073 | .928 | .992 |

Mixed performance and an early plateau. We did not establish sustained gains,
human efficiency or lower total cost.

### 2. Does the decision or the predictor matter more?

[crossover.py](crossover.py) uses another 64 recipients per family. Give both
readers identical observations chosen by either reader, a blind high-coverage
rule or random order. At 32 settings the trained reader's switch MSE was .852
on its own decisions vs .621 with coverage. Holding the collected data fixed
and removing the neural correction from the first condition gives .837.
On waves the corresponding values are 1.010, 1.022 and .969. Coverage helps
on switch, with no general win. The first rule targets low responses, so it
can sacrifice global predictive accuracy. We need to reward future learning
directly and test it independently.

### 3. Does paying for an experiment help a later problem?

The follow-up [decision rule](DESIGN.md) was committed before the result.
[successor.py](successor.py) is a separate diagnostic. Its learned head ranks
experiments from supplied features and a fixed random nonlinear projection.
It sees the marginal prediction benefit of eight counterfactual actions during
practice, with a blind head fitted on the same trials. At evaluation it first
sees eight source settings and buys eight more, one at a time. It gets no
target responses during selection. A simple ridge reader pools the source
measurements with eight later calibration labels and predicts 24 held questions.
The later task is the same latent function at independent settings with a change
of units. The reversal test flips the sign. This is deliberately a small step
toward continual learning. The system is handed the grouping and blindly pools
raw observations. It has no learned mechanism for deciding whether to trust them.

| Source evidence | Switch | Switch reversed | Wave | Wave reversed |
|---|---:|---:|---:|---:|
| None, target ridge | 1.345 | 1.345 | 1.842 | 1.842 |
| Initial eight only | 1.067 | 2.057 | 1.757 | 2.140 |
| Uniform | .915 | 2.305 | 1.616 | 2.115 |
| Coverage | .929 | 2.405 | 1.652 | 1.932 |
| Trained blind | .894 | 2.353 | 1.591 | 2.133 |
| Reversed order of measured feedback | .905 | 2.369 | 1.629 | 2.149 |
| Trained with feedback | .889 | 2.306 | 1.556 | 2.306 |

Failed the 10% advancement rule against both controls in both families.
Savings over trained blind were .0044 ± .0446 and .0354 ± .0476. Against
coverage they were .0392 ± .0739 and .0962 ± .0773. These are means ± two
standard errors over 64 recipient pairs per family, averaging four seeds
within each pair. The same training seeds are used across recipients. These
intervals are conditional on those seeds. Per-seed outcomes are in the data.

The no-memory comparison uses fewer observations. It tests transfer, not sample
efficiency. A post hoc mean-only predictor using just eight target labels
achieved 1.577 on switch and 1.542 on wave. On independent noise, active pooling
achieved 2.203 vs target-only ridge 2.547 and target mean 1.788. Apparent wins
over a weak baseline can come from variance reduction alone.

### 4. Does the update help on an engineering task?

[investigate.py](investigate.py) freezes the **512-problem** checkpoint of the
first experiment, seed 421, without kernel training. It predicts log latency
corrections around an engineered prior. The host enumerates bounded executable
matrix product trees with choices about order, layout and packing. A policy
selects from them. [kernels.py](kernels.py) lowers each tree into NumPy CPU
operations and checks it against a float64 reference. Inputs are finite float32
arrays with a strided factor. A fresh process validates exports on seven new
input batches in randomized order. Identical plans share a timing. No claim
about generated CUDA, chip design, novel algorithms or arbitrary programs.

On 24 tasks, geometric mean latency ratios for the adaptive collector were
.971 vs cached dynamic programming, .999 vs state reset, .999 vs plain ridge,
1.002 vs feedback-blind exploration with the same geometric uncertainty, and
.995 vs crossed outcomes. Its ninth action differed from blind exploration on
12/24 tasks. It beat cached dynamic programming on nine, tied on seven and
lost on eight. Only the nine had a finite estimated break-even call count.
The .463 ratio vs ordinary multi_dot includes replanning by the library and
is a poor measure of learning. There is no convincing transfer gain.

The reset drops the numerical prefix from proposals. All arms still use the
real best measured candidate for export. Replay remeasures the original plans,
so it can learn about noise. Restart and random receive full budgets. Stopping
is an explicit heuristic. Compute varies even when the probe counts match.
The bound is 32 paid timings per arm, each with validation and 12 timed calls.
Large search spaces, high CPU noise and hand-supplied features limit inference.

## Reproduce the development experiments

Use a clean directory on this branch with Python 3.12 and NumPy 2.3.5. No
network, pretrained teacher, downloaded data or GPU required. Run from the
repository root. Use new output paths for repeated experiments.

    cd engineering
    python3 -B -m unittest -v test_engineering
    python3 -B study.py --output study.json
    python3 -B crossover.py --output cross.json
    python3 -B successor.py --output later.json
    python3 -B investigate.py --practice 512 --tasks 24 --output kernel.json
    mkdir -p replay
    cp study.json cross.json later.json kernel.json replay/
    (cd replay && python3 -B ../summarize.py)

[evidence.json](evidence.json) retains compact per-task contrasts, seed means,
selected plans, timings and practice counts. Local raw traces contain all
candidate measurements and decisions. They are regenerated by the commands
and are excluded from this branch. The public seeds are development only.
Weights are regenerated from scratch. The digest check binds corresponding
numeric checkpoints between scripts on the same installation. Timing and
numerical trajectories may vary by host.

The recorded research passes took about 21.6, 17.3, 7.9 and 18.2 seconds of
wall time respectively on this CPU host, excluding development and testing.
Successor training used 512 episodes per seed with 4,096 candidate and 512
reference fits, about 26,400 distinct response labels used per seed. The kernel
pilot used 22,050 prior synthetic responses and about 0.25 seconds of prior
training. Its repayment estimate charges that training over 24 tasks plus
logical search wall time including rejected probes minus DP setup, divided by
the latency saved per call. Grading is recorded separately. This is a
projection for repeated calls under fixed conditions, not all-in evidence.

The experiment order matters. Kernel plumbing was developed with small smoke
tests. The crossover followed the first observations. The successor pilot was
planned after the crossover. None is an independently sealed result. A future
worker must use genuinely fresh sources to confirm a research claim.
