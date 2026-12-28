# The 18 conclusions, recomputed from the records

Verdicts follow the rules frozen before the confirmation worlds were drawn (`claims.py`). Intervals: 95 %, kinds of worlds, worlds and trainings resampled.

| # | Question | Verdict | Main measurement |
|---|---|---|---|
| 1 | Does the system learn genuinely unfamiliar laws? | **INCONCLUSIVE** | own against foreign evidence +2.168 [+1.809, +2.521]; 58% of 24 unfamiliar kinds at 12.5 % unexplained variance or less after 12 experiments |
| 2 | Does it extract more useful knowledge from identical observations? | **INCONCLUSIVE** | against the best strong baseline (hand), same evidence: +0.208 [+0.038, +0.451] log units |
| 3 | Does it independently choose more informative experiments? | **INCONCLUSIVE** | learned chooser against the best fixed rule (info): +0.014 [-0.187, +0.238]; against random +0.313 [-0.068, +0.736] |
| 4 | Does it recognize experiments with delayed value? | **SUPPORTED** | three-step chains with more instruments than practised: +2.225 [+2.053, +2.400] against the best one-step choice that knows the truth; prepares first in 100% |
| 5 | Does it construct computational representations that were absent from its initial architecture? | **INCONCLUSIVE** | programs invented from own evidence: +0.103 [-0.001, +0.267] over 24 kinds, something adopted in 21% of worlds (shuffled evidence 3%) |
| 6 | Can a discovery from one experiment transfer to another world? | **INCONCLUSIVE** | kinds with a missing primitive: +0.237 [-0.013, +0.546] in the next world (54% of 24 pairs invented something; a person's program gives +0.683 [+0.096, +1.123]) |
| 7 | Does previous experience improve acquisition efficiency after controlling for prior knowledge? | **INCONCLUSIVE** | experiments to 12.5 % unexplained: 13.4 without practice, 13.6 with a hand-written library, 11.6 with practice; log ratio +0.280 [-0.033, +0.631] |
| 8 | Does that advantage persist as previous experience increases? | **INCONCLUSIVE** | last step of experience: network 280 to 600 worlds -0.005 [-0.051, +0.037], library 60 to 240 worlds +0.043 [-0.084, +0.184] |
| 9 | Does it generalize to structurally unfamiliar mathematical families? | **SUPPORTED** | the learner with practice against the same learner without +0.387 [+0.217, +0.567]; better on 83% of 24 kinds, worst crucible_scm_delay_gate -0.24 |
| 10 | Does it transfer between independent environments? | **UNSUPPORTED** | physics start against fresh start: -0.067 [-0.155, +0.020] with 20 real problems, +0.060 [-0.031, +0.171] with 360 |
| 11 | Does simulated learning improve real AI research? | **INCONCLUSIVE** | learner prepared by physics and real training against real training only: log cost ratio +0.091 [-0.026, +0.218]; physics only -0.011 [-0.095, +0.074] |
| 12 | Can the system discover a training algorithm that reduces actual neural training cost? | **INCONCLUSIVE** | rule search_taught.tuned.1#1 against tuned adamw: log cost ratio -0.048 [-0.624, +0.527] over 6 data/architecture pairs |
| 13 | Can the system autonomously improve its own learner? | **INCONCLUSIVE** | rules written for the learner that has the learned law: +0.098 [-0.004, +0.204] on unfamiliar mechanisms (untrained improver +0.121 [+0.027, +0.231], random programs +0.071 [-0.005, +0.149]); for the learner without it +0.014 [-0.062, +0.131]; three other new learners as a person left them +0.143 [+0.011, +0.261] |
| 14 | Can it autonomously improve its own improvement procedure? | **INCONCLUSIVE** | from a beginning that ignores its own expectations: third self-edited improver against equally practised fixed structure +0.087 [+0.000, +0.215], lineages {'0': 0.1553, '1': 0.0, '2': 0.105}; from the best beginning a person wrote +0.029 [-0.023, +0.112]. Ordinary learning with fixed structure against the untrained beginning: +0.119 [+0.028, +0.231] |
| 15 | Do gains continue across successive generations? | **INCONCLUSIVE** | raw_self1 against I0 +0.033 [-0.008, +0.134]; raw_self2 against raw_self1 +0.011 [-0.010, +0.052]; raw_self3 against raw_self2 +0.042 [-0.004, +0.140] |
| 16 | Does the system outperform conventional training after all computational costs are included? | **UNSUPPORTED** | all costs shared over 46 trainings: log ratio -1.902 [-2.063, -1.737]; experiments alone +0.268 [-0.135, +0.787] |
| 17 | What evidence supports or contradicts the possibility of eventual orders-of-magnitude efficiency gains? | **UNSUPPORTED** | largest measured saving: factor 1.53 [1.09, 2.25] (experience, goal -1.0); gains with more experience flatten |
| 18 | What is currently the most important obstacle to developing a substantially more efficient general learning algorithm? | **INCONCLUSIVE** | largest gain from replacing one part: the missing primitive written by a person +0.683 [+0.096, +1.123]; next: three times the evidence (4 to 12 experiments) +0.341 [+0.132, +0.526] |

## 1. Does the system learn genuinely unfamiliar laws?

**INCONCLUSIVE**. own against foreign evidence +2.168 [+1.809, +2.521]; 58% of 24 unfamiliar kinds at 12.5 % unexplained variance or less after 12 experiments

Rule: after 12 experiments the error with its own evidence is lower than with the evidence of another world by more than the margin (log units), and at least two thirds of the 24 unfamiliar kinds reach 12.5 % unexplained variance or less; unsupported if the first fails or fewer than one third get there.

- gain from own evidence: +2.168 [+1.809, +2.521]
- share of kinds: 0.583
- by kind: adaptive: -3.58; bingham: -3; clinic: -1.4; confidence: -0.181; crossgate: -2.91; crucible_scm_delay: -0.0111; crucible_scm_delay_gate: -0.585; epidemic: -3.08; glycolysis: -1.92; highwater: -2.01; lateproduct: -2.25; leader: -3.95; liebig: -2.23; old_budget: -4.04; old_gyro: -1.22; old_thermal: -4.07; pendulum2: -0.657; phases: 0.204; queues: -1.98; ratio: -1.99; routes: -4.49; scar: -2.74; settling: -2.76; turbulence: -3.56

## 2. Does it extract more useful knowledge from identical observations?

**INCONCLUSIVE**. against the best strong baseline (hand), same evidence: +0.208 [+0.038, +0.451] log units

Rule: mean error over 1-12 experiments lower than the best strong baseline without learned representation (hand-written terms with trained weighing, random features with trained weighing, Gaussian process) by more than 0.1 log units, on the same histories.

- hand: +0.208 [+0.038, +0.451]
- frozen: +0.207 [+0.083, +0.350]
- gp_raw: +0.387 [+0.217, +0.567]
- hand at 1 experiments: +0.133 [+0.019, +0.271]
- hand at 4 experiments: +0.171 [-0.021, +0.424]
- hand at 12 experiments: +0.322 [+0.083, +0.658]
- corrected against old first-cycle learner: credit known: 1: +0.117 [+0.025, +0.219]; 2-4: +0.059 [-0.022, +0.165]; 6-10: +0.015 [-0.055, +0.123]; 16-32: -0.014 [-0.070, +0.052]; runs known: 1: +0.105 [+0.020, +0.209]; 2-4: -0.010 [-0.085, +0.084]; 6-10: -0.057 [-0.135, +0.023]; 16-32: -0.072 [-0.136, -0.016]; full known: 1: +0.093 [+0.018, +0.173]; 2-4: -0.034 [-0.103, +0.041]; 6-10: -0.067 [-0.135, -0.000]; 16-32: -0.069 [-0.121, -0.018]; credit laws: 1: +0.068 [+0.001, +0.132]; 2-4: +0.038 [-0.017, +0.110]; 6-10: -0.006 [-0.067, +0.056]; 16-32: -0.011 [-0.075, +0.054]; runs laws: 1: +0.071 [+0.009, +0.141]; 2-4: +0.007 [-0.044, +0.063]; 6-10: -0.056 [-0.106, -0.010]; 16-32: -0.061 [-0.113, -0.013]; full laws: 1: +0.094 [+0.024, +0.161]; 2-4: +0.055 [-0.029, +0.146]; 6-10: -0.020 [-0.092, +0.050]; 16-32: -0.046 [-0.121, +0.031]; credit simulators: 1: +0.064 [-0.029, +0.170]; 2-4: +0.065 [+0.007, +0.152]; 6-10: +0.001 [-0.062, +0.079]; 16-32: -0.004 [-0.081, +0.062]; runs simulators: 1: +0.028 [-0.145, +0.150]; 2-4: +0.068 [-0.004, +0.144]; 6-10: +0.021 [-0.030, +0.072]; 16-32: +0.011 [-0.024, +0.048]; full simulators: 1: +0.052 [-0.057, +0.153]; 2-4: +0.060 [-0.022, +0.117]; 6-10: +0.011 [-0.041, +0.054]; 16-32: -0.004 [-0.055, +0.039]

## 3. Does it independently choose more informative experiments?

**INCONCLUSIVE**. learned chooser against the best fixed rule (info): +0.014 [-0.187, +0.238]; against random +0.313 [-0.068, +0.736]

Rule: on unfamiliar physical worlds the learned chooser ends better than the best fixed rule (chosen among random, information, filling, focus by their own results, which favours them) by more than 0.05.

- random: +0.313 [-0.068, +0.736]
- info: +0.014 [-0.187, +0.238]
- fill: +0.120 [-0.058, +0.296]
- focus: +0.031 [-0.165, +0.247]
- same network, immediate gain only: -0.038 [-0.231, +0.156]

## 4. Does it recognize experiments with delayed value?

**SUPPORTED**. three-step chains with more instruments than practised: +2.225 [+2.053, +2.400] against the best one-step choice that knows the truth; prepares first in 100%

Rule: on fresh tasks with prerequisites, also with more instruments than ever practised, better than the best one-step chooser that knows the truth and better than the same network trained on immediate gains, each by more than 0.1.

- puzzle2: against the best one-step choice: +0.531 [+0.431, +0.639]; against the same network, immediate gain only: +2.542 [+2.346, +2.739]; against the written solution: +0.000 [+0.000, +0.000]; first experiment prepares: 1
- puzzle3: against the best one-step choice: +2.250 [+2.081, +2.433]; against the same network, immediate gain only: +3.078 [+2.745, +3.370]; against the written solution: +0.001 [+0.000, +0.002]; first experiment prepares: 1
- puzzle3g5: against the best one-step choice: +2.225 [+2.053, +2.400]; against the same network, immediate gain only: +2.515 [+2.336, +2.698]; against the written solution: -0.040 [-0.094, +0.000]; first experiment prepares: 1

## 5. Does it construct computational representations that were absent from its initial architecture?

**INCONCLUSIVE**. programs invented from own evidence: +0.103 [-0.001, +0.267] over 24 kinds, something adopted in 21% of worlds (shuffled evidence 3%)

Rule: programs invented from the world's own evidence lower the error on later experiments by more than 0.05 with the same updater, and by more than programs invented from shuffled evidence.

- own: +0.103 [-0.001, +0.267]
- unrelated: -0.019 [-0.049, +0.004]
- shuffled: +0.000 [+0.000, +0.000]
- noise: +0.000 [+0.000, +0.000]
- own against shuffled: +0.103 [-0.001, +0.267]
- adopted: own: 0.212; unrelated: 0.303; shuffled: 0.0303; noise: 0

## 6. Can a discovery from one experiment transfer to another world?

**INCONCLUSIVE**. kinds with a missing primitive: +0.237 [-0.013, +0.546] in the next world (54% of 24 pairs invented something; a person's program gives +0.683 [+0.096, +1.123])

Rule: kinds with a missing primitive: with the invention from world A the error in world B is lower by more than 0.05, and lower than with a random program and with an invention from another kind.

- against no program: +0.237 [-0.013, +0.546]
- against a random program: +0.239 [+0.008, +0.519]
- against an invention from another kind: +0.233 [-0.005, +0.518]
- written by a person: +0.683 [+0.096, +1.123]
- in a world of another kind: -0.077 [-0.179, +0.000]
- all unfamiliar kinds: +0.069 [+0.001, +0.157]
- network that grows, programs before capacity: +0.369 [+0.000, +0.842]
- network that grows, capacity before programs: +0.248 [+0.000, +0.605]
- network that grows: error with the invention, programs first against capacity first: +0.124 [-0.081, +0.352]

## 7. Does previous experience improve acquisition efficiency after controlling for prior knowledge?

**INCONCLUSIVE**. experiments to 12.5 % unexplained: 13.4 without practice, 13.6 with a hand-written library, 11.6 with practice; log ratio +0.280 [-0.033, +0.631]

Rule: all learners predict the same before the first experiment; the practised learner needs at least 10 % fewer experiments (log ratio of cost to 12.5 % unexplained variance) than the unpractised one and than the one with a generous hand-written library.

- practised network: against the same learner without practice: +0.280 [-0.033, +0.631]; against it with a generous library written by a person: +0.343 [+0.005, +0.700]
- practised network and practised programs: against the same learner without practice: +0.149 [-0.060, +0.393]; against it with a generous library written by a person: +0.212 [-0.025, +0.456]
- practised network, programs and trust in explanations: against the same learner without practice: +0.121 [-0.095, +0.367]; against it with a generous library written by a person: +0.184 [-0.051, +0.434]
- first network and practised programs: against the same learner without practice: +0.272 [+0.064, +0.501]; against it with a generous library written by a person: +0.193 [-0.143, +0.542]
- first network: against the same learner without practice: +0.483 [+0.243, +0.759]; against it with a generous library written by a person: +0.404 [+0.019, +0.807]
- practised programs only: against the same learner without practice: -0.040 [-0.290, +0.221]; against it with a generous library written by a person: -0.120 [-0.451, +0.225]
- counts of fixed programs only: against the same learner without practice: -0.115 [-0.474, +0.234]; against it with a generous library written by a person: -0.194 [-0.424, -0.001]
- remembered worlds only: against the same learner without practice: -0.049 [-0.381, +0.270]; against it with a generous library written by a person: -0.129 [-0.384, +0.066]
- error over 1-16 experiments: practised network against none: +0.347 [+0.133, +0.604]; practised programs added: -0.132 [-0.219, -0.041]; learned trust in explanations added: +0.081 [+0.017, +0.144]
- experiments: after_raw_base: 13.4; after_raw_rich: 13.6; grown_base: 11.6; after_lived: 11.9; believe: 11.7; both.w240: 12.8; net.w600: 12.1; library.w240: 14.5; counts.w960: 15.1; episodes.w960: 13.9; base: 14.3; rich: 13.6
- largest difference before the first experiment: 0

## 8. Does that advantage persist as previous experience increases?

**INCONCLUSIVE**. last step of experience: network 280 to 600 worlds -0.005 [-0.051, +0.037], library 60 to 240 worlds +0.043 [-0.084, +0.184]

Rule: error over 1-16 experiments still falls by more than 0.02 between the last two amounts of experience for the network and for the library.

- net: 40 to 120 worlds: +0.055 [-0.009, +0.123]; 120 to 280 worlds: +0.026 [-0.028, +0.084]; 280 to 600 worlds: -0.005 [-0.051, +0.037]
- library: 15 to 60 worlds: -0.152 [-0.323, +0.007]; 60 to 240 worlds: +0.043 [-0.084, +0.184]
- both: 15 to 60 worlds: -0.043 [-0.166, +0.092]; 60 to 240 worlds: +0.098 [-0.025, +0.202]

## 9. Does it generalize to structurally unfamiliar mathematical families?

**SUPPORTED**. the learner with practice against the same learner without +0.387 [+0.217, +0.567]; better on 83% of 24 kinds, worst crucible_scm_delay_gate -0.24

Rule: the practised learner beats the same learner before any practice by more than 0.1 on average over 24 unfamiliar kinds, and on at least 80 % of the kinds.

- gain: +0.387 [+0.217, +0.567]
- by kind: adaptive: 0.3; bingham: 1.2; clinic: 0.049; confidence: -0.136; crossgate: 0.729; crucible_scm_delay: -0.03; crucible_scm_delay_gate: -0.24; epidemic: 0.042; glycolysis: 0.926; highwater: 0.125; lateproduct: 0.488; leader: 1.08; liebig: 0.543; old_budget: 0.629; old_gyro: 0.24; old_thermal: 1.23; pendulum2: 0.153; phases: -0.106; queues: 0.059; ratio: 0.2; routes: 0.759; scar: 0.407; settling: 0.203; turbulence: 0.44

## 10. Does it transfer between independent environments?

**UNSUPPORTED**. physics start against fresh start: -0.067 [-0.155, +0.020] with 20 real problems, +0.060 [-0.031, +0.171] with 360

Rule: start from physics practice against fresh start with the same real-training experience, at 20 and at 360 problems, both above 0.05; and above a start from the same numbers in shuffled order.

- all, 20 real problems: -0.067 [-0.155, +0.020]
- updater, 20 real problems: +0.005 [-0.066, +0.081]
- features, 20 real problems: +0.013 [-0.067, +0.096]
- shuffled, 20 real problems: -0.050 [-0.134, +0.035]
- all against shuffled, 20: -0.017 [-0.124, +0.061]
- all, 360 real problems: +0.060 [-0.031, +0.171]
- updater, 360 real problems: +0.024 [-0.040, +0.094]
- features, 360 real problems: +0.048 [-0.049, +0.164]
- shuffled, 360 real problems: +0.009 [-0.129, +0.190]
- all against shuffled, 360: +0.051 [-0.042, +0.139]
- all against equally long practice on real problems only: -0.001 [-0.088, +0.082]
- mixed against equally long practice on real problems only: +0.041 [-0.089, +0.177]

## 11. Does simulated learning improve real AI research?

**INCONCLUSIVE**. learner prepared by physics and real training against real training only: log cost ratio +0.091 [-0.026, +0.218]; physics only -0.011 [-0.095, +0.074]

Rule: cost until the goal in real training (log ratio): learner with physics practice cheaper than the same learner without, by more than 5 %.

- physics against fresh, plain: -0.011 [-0.095, +0.074]
- both against fresh, plain: +0.091 [-0.026, +0.218]
- mixed against fresh, plain: +0.034 [-0.058, +0.143]
- physics against fresh, list2: +0.009 [-0.050, +0.067]
- both against fresh, list2: +0.013 [-0.029, +0.077]
- mixed against fresh, list2: -0.025 [-0.076, +0.007]

## 12. Can the system discover a training algorithm that reduces actual neural training cost?

**INCONCLUSIVE**. rule search_taught.tuned.1#1 against tuned adamw: log cost ratio -0.048 [-0.624, +0.527] over 6 data/architecture pairs

Rule: update rule built by the improver, chosen on practice problems, cheaper than the best of tuned gradient descent, momentum and AdamW, the last two also with a cosine schedule (chosen on the same practice problems), by more than 5 % in multiplications.

- found (improver) against sgd: +0.290 [-0.046, +0.686]
- found (improver) against momentum: +0.357 [+0.037, +0.733]
- found (improver) against adamw: -0.048 [-0.624, +0.527]
- found (improver) against momentum cosine: +0.276 [-0.147, +0.719]
- found (improver) against adamw cosine: +0.292 [-0.024, +0.683]
- found (improver, nothing learned) against sgd: +0.006 [-0.210, +0.211]
- found (improver, nothing learned) against momentum: +0.073 [-0.011, +0.229]
- found (improver, nothing learned) against adamw: -0.332 [-0.805, +0.018]
- found (improver, nothing learned) against momentum cosine: -0.008 [-0.211, +0.196]
- found (improver, nothing learned) against adamw cosine: +0.008 [-0.263, +0.224]
- found (random search) against sgd: -0.101 [-0.291, +0.015]
- found (random search) against momentum: -0.033 [-0.133, +0.018]
- found (random search) against adamw: -0.438 [-0.898, -0.083]
- found (random search) against momentum cosine: -0.115 [-0.422, +0.004]
- found (random search) against adamw cosine: -0.098 [-0.334, +0.029]
- chosen: found (improver): search_taught.tuned.1#1; found (improver, nothing learned): search_fixed.tuned.0#0; found (random search): search_uniform.tuned.2#2

## 13. Can the system autonomously improve its own learner?

**INCONCLUSIVE**. rules written for the learner that has the learned law: +0.098 [-0.004, +0.204] on unfamiliar mechanisms (untrained improver +0.121 [+0.027, +0.231], random programs +0.071 [-0.005, +0.149]); for the learner without it +0.014 [-0.062, +0.131]; three other new learners as a person left them +0.143 [+0.011, +0.261]

Rule: learning rules written by the improver after its practice (without a person's help) for the learner that already has the learned law lower its error on unfamiliar mechanisms by more than 0.02.

- hybrid, improver: +0.121 [+0.027, +0.231]
- programs, improver: +0.010 [-0.074, +0.137]
- hybrid, taught: +0.098 [-0.004, +0.204]
- programs, taught: +0.014 [-0.062, +0.131]
- hybrid, uniform: +0.071 [-0.005, +0.149]
- programs, uniform: +0.042 [-0.091, +0.218]
- every search: hybrid, improver: [0.033, 0.149, 0.153, 0.163]; programs, improver: [-0.022, 0.083, 0.0, -0.061]; hybrid, taught: [0.057, 0.148, 0.057, 0.149]; programs, taught: [0.0, 0.083, 0.0, -0.061]; hybrid, uniform: [0.064, 0.066, 0.071, 0.074]; programs, uniform: [0.0, 0.081, -0.073, 0.074]
- new learners, healthy: I0: +0.133 [+0.012, +0.235]; mixed_up: +0.113 [+0.023, +0.183]; prac1: +0.143 [+0.011, +0.261]; prac3: +0.145 [+0.010, +0.267]; raw_prac1: +0.133 [+0.012, +0.235]; raw_prac3: +0.133 [+0.012, +0.235]; raw_self1: +0.123 [+0.011, +0.228]; raw_self2: +0.133 [+0.016, +0.249]; raw_self3: +0.144 [+0.025, +0.273]; self1: +0.142 [+0.007, +0.261]; self2: +0.144 [+0.018, +0.259]; self3: +0.140 [+0.009, +0.256]
- new learners, damaged: I0: +0.716 [+0.339, +1.151]; mixed_up: +0.757 [+0.339, +1.258]; prac1: +0.869 [+0.343, +1.493]; prac3: +0.835 [+0.343, +1.405]; raw_prac1: +0.716 [+0.339, +1.151]; raw_prac3: +0.716 [+0.339, +1.151]; raw_self1: +0.749 [+0.344, +1.225]; raw_self2: +0.760 [+0.346, +1.231]; raw_self3: +0.803 [+0.348, +1.322]; self1: +0.831 [+0.340, +1.464]; self2: +0.863 [+0.343, +1.474]; self3: +0.864 [+0.343, +1.484]

## 14. Can it autonomously improve its own improvement procedure?

**INCONCLUSIVE**. from a beginning that ignores its own expectations: third self-edited improver against equally practised fixed structure +0.087 [+0.000, +0.215], lineages {'0': 0.1553, '1': 0.0, '2': 0.105}; from the best beginning a person wrote +0.029 [-0.023, +0.112]. Ordinary learning with fixed structure against the untrained beginning: +0.119 [+0.028, +0.231]

Rule: two lines of improvers start from programs that learn what changes are worth but do not use it; on damaged versions of three kinds of learners never met before the third generation that also works on its own programs is better than the third generation with fixed programs and the same number of evaluations by more than 0.02, in each of the three lineages. Reported next to it and not decisive: the same comparison from the best beginning a person wrote.

- main: +0.087 [+0.000, +0.215]
- lineages: 0: 0.155; 1: 0; 2: 0.105
- from the best beginning of a person: third against fixed structure: +0.029 [-0.023, +0.112]
- third against the best fixed structure of a person: -0.032 [-0.142, +0.062]
- third against the untrained beginning: +0.087 [+0.000, +0.215]
- ordinary learning, best fixed structure, against the untrained beginning: +0.119 [+0.028, +0.231]
- ordinary learning with exchanged results against the untrained beginning (control): +0.041 [-0.058, +0.172]
- real against exchanged results: +0.113 [+0.023, +0.216]
- learners as a person left them: third against fixed structure: +0.011 [-0.027, +0.050]; from the best beginning of a person: third against fixed structure: -0.005 [-0.045, +0.035]; third against the best fixed structure of a person: -0.001 [-0.055, +0.049]; third against the untrained beginning: +0.011 [-0.027, +0.050]; ordinary learning, best fixed structure, against the untrained beginning: +0.011 [-0.018, +0.052]; ordinary learning with exchanged results against the untrained beginning (control): -0.020 [-0.073, +0.009]; real against exchanged results: +0.030 [-0.007, +0.082]

## 15. Do gains continue across successive generations?

**INCONCLUSIVE**. raw_self1 against I0 +0.033 [-0.008, +0.134]; raw_self2 against raw_self1 +0.011 [-0.010, +0.052]; raw_self3 against raw_self2 +0.042 [-0.004, +0.140]

Rule: on the same problems each generation of the self-edited line (from the beginning that does not use its expectations) better than the one before (first against the beginning, second against first, third against second), every interval above zero.

- raw_self1 against I0: ([0.0331, -0.0082, 0.1343], {'0': 0.0993, '1': 0.0, '2': 0.0})
- raw_self2 against raw_self1: ([0.0114, -0.0096, 0.0525], {'0': 0.0343, '1': 0.0, '2': 0.0})
- raw_self3 against raw_self2: ([0.0422, -0.0042, 0.1395], {'0': 0.0217, '1': 0.0, '2': 0.105})
- self1 against I0: ([0.1149, -0.0, 0.2535], {'0': 0.0676, '1': 0.1779, '2': 0.0991})
- self2 against self1: ([0.0318, -0.016, 0.0968], {'0': 0.0777, '1': -0.001, '2': 0.0186})
- self3 against self2: ([0.0016, -0.0472, 0.045], {'0': -0.0273, '1': 0.0161, '2': 0.016})
- prac1 against I0: ([0.1534, 0.0285, 0.329], {'0': 0.078, '1': 0.2636, '2': 0.1186})
- prac3 against prac1: ([-0.0345, -0.169, 0.0501], {'0': 0.0375, '1': -0.1455, '2': 0.0047})
- raw_prac1 against I0: ([0.0, 0.0, 0.0], {'0': 0.0, '1': 0.0, '2': 0.0})
- raw_prac3 against raw_prac1: ([0.0, 0.0, 0.0], {'0': 0.0, '1': 0.0, '2': 0.0})

## 16. Does the system outperform conventional training after all computational costs are included?

**UNSUPPORTED**. all costs shared over 46 trainings: log ratio -1.902 [-2.063, -1.737]; experiments alone +0.268 [-0.135, +0.787]

Rule: multiplications until the goal including the learner's own thinking, its practice and its tuning shared over the confirmation problems, against tuned AdamW with its tuning shared the same way.

- experiments alone: +0.268 [-0.135, +0.787]
- with its thinking: -0.978 [-1.762, -0.106]
- with thinking, practice and tuning: -1.902 [-2.063, -1.737]
- one real run (multiplications): 1.68e+08
- one choice (multiplications): 1.3e+09
- practice (multiplications): 2.86e+12
- tuning (multiplications): 4.65e+11

## 17. What evidence supports or contradicts the possibility of eventual orders-of-magnitude efficiency gains?

**UNSUPPORTED**. largest measured saving: factor 1.53 [1.09, 2.25] (experience, goal -1.0); gains with more experience flatten

Rule: supported only if a tenfold saving is measured somewhere (interval above log 10); unsupported if the largest measured saving is below tenfold and gains flatten with experience; otherwise inconclusive.

- experience, goal -1.0: +0.427 [+0.087, +0.812]
- experience, goal -2.0: +0.280 [-0.033, +0.631]
- experience, goal -3.0: +0.325 [+0.059, +0.643]
- real training, learner both list2 momentum: -0.333 [-0.915, +0.232]
- real training, learner both list2 adamw: -0.068 [-0.252, +0.045]
- real training, learner both plain momentum: -0.639 [-1.149, -0.208]
- real training, learner both plain adamw: -0.344 [-0.908, +0.131]
- real training, learner fresh list2 momentum: -0.325 [-0.910, +0.241]
- real training, learner fresh list2 adamw: -0.103 [-0.367, +0.049]
- real training, learner fresh plain momentum: -0.599 [-1.122, -0.163]
- real training, learner fresh plain adamw: -0.566 [-1.065, -0.155]
- real training, learner mixed list2 momentum: -0.359 [-0.931, +0.198]
- real training, learner mixed list2 adamw: -0.117 [-0.409, +0.044]
- real training, learner mixed plain momentum: -0.619 [-1.109, -0.197]
- real training, learner mixed plain adamw: -0.477 [-1.025, +0.013]
- real training, learner physics list2 momentum: -0.330 [-0.875, +0.219]
- real training, learner physics list2 adamw: -0.079 [-0.386, +0.124]
- real training, learner physics plain momentum: -0.554 [-1.093, -0.103]
- real training, learner physics plain adamw: -0.632 [-1.143, -0.189]
- ceiling: always the best schedule of the menu at once, against the best conventional list: +0.867 [+0.356, +1.438]

## 18. What is currently the most important obstacle to developing a substantially more efficient general learning algorithm?

**INCONCLUSIVE**. largest gain from replacing one part: the missing primitive written by a person +0.683 [+0.096, +1.123]; next: three times the evidence (4 to 12 experiments) +0.341 [+0.132, +0.526]

Rule: replace one part at a time by a privileged one (missing primitive given; best choice of experiment; three times the evidence; three times the training) and rank the gains; supported if the largest gain's interval lies above the mean of the second.

- three times the evidence (4 to 12 experiments): +0.341 [+0.132, +0.526]
- twice the training on the same worlds: +0.006 [-0.008, +0.018]
- the missing primitive written by a person: +0.683 [+0.096, +1.123]
- the better of learned and fixed choice of experiments, against random: +0.313 [-0.068, +0.736]
