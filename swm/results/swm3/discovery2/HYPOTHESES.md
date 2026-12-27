# Hypotheses, cycle 2

Two histories are kept apart. Nothing in the first may be reported as an idea of the learning system.

## 1. Proposed by Claude, the research engineer

| Id | Hypothesis | Test | State |
|---|---|---|---|
| C1 | Much of the first cycle's plateau after ten runs came from never being trained on more than ten | E1 `old` against `credit`, `runs`, `full` | running |
| C2 | A learned prior over laws plus programs only for the unexplained rest beats either alone | E3 exams, with and without the network | no difference on ordinary dev families so far |
| C3 | One surprise is enough to form an idea that shortens learning of the next world | E3 `surprise` with random, wrong and oracle ideas | pilot positive for two of three kinds |
| C4 | Choosing experiments by immediate information fails when information is delayed | E2 puzzles | shown for the rule; learned policy open |
| C5 | Variety of mechanisms matters independently of the amount of data | E5 `kinds*` at equal worlds and steps | defined |
| C6 | An improver needs targets with headroom; a saturated target makes any improver look useless | E8 headroom measurements | measured, see failure ledger |
| C8 | Doubting old evidence and inventing a new representation compete for the same surprise; a learner that doubts first never invents | E1 growth, updater `revised` against `law` | pilot agrees |
| C9 | The learner's own computing outweighs what it saves on networks as small as ours; the saving can only pay above a certain network size | claim 16, cost per choice against cost per run | computed by hand, measurement open |
| C10 | The learner is held back by the fixed size of its representation, not by noise or evidence; a representation that grows with the evidence removes this | `limits.study`: basis against kernel at 12, 24 and 48 runs, with real and perfect sensors; ablations `kernel_noise`, `kernel_fixed`, `kernel_plain`, `gp_raw` | one training, over 1-12 runs: new laws of the 40 practised kinds +0.11 [0.04, 0.19], the 11 unfamiliar development kinds +0.03 [-0.10, 0.18]; unfamiliar kinds at 48 runs +0.40 [0.00, 1.03]; two more trainings and the ablations open |
| C11 | With a network that can fit anything smooth, inventing programs loses its value except for memory and hidden state | E3.surprise_grown against E3.surprise | not confirmed on development pairs: inventions still help in all three kinds, but the network took half of their value, see C12 |
| C12 | A learner whose capacity follows the evidence must explain first and grow afterwards; sized on raw evidence, the flexible part swallows what an abstraction should say and spoils its transfer | `E3.surprise_later` (programs first) against `E3.surprise_grown` (capacity first), same network, worlds and seeds; also with a correct idea written by a person | supported on development pairs: error with the invention +0.38 [0.15, 0.71] better, with a correct idea +0.41 [0.18, 0.65]; fresh pairs in the confirmation (`C3g`, `C3h`) |
| C13 | An improver can only learn to improve on problems where something can be won. Damaging working learners at random makes such problems without end; from them it can learn what a change of a program is worth, and this carries over to learners it never practised on | `repair.py`, `E9.exam.*`: untrained improver, experience with exchanged results, amount of practice, healthy learners, learners never practised on | first look (240 problems, 16 new problems per kind, 40 measurements each): repaired more than untrained by 0.24 (`fast`), 0.70 (`ridge`), 0.50 (`tracer`), 0.48 +- 0.18 (`echo`, never practised on); exchanged results: about 0; three seeds running |
| C14 | Experience is wasted not because the programs are wrong but because the learner does not know how far to believe an explanation while evidence is scarce; this can be learned from its own later experiments, without any answer from outside | `credence.py`, `E10.exam.believe_*`: old rule, a person's repair, exchanged later evidence, best explanation in hindsight | practised kinds left out: error on later experiments -1.40 against -1.27 (old rule) and -1.28 (person), bound -1.50, exchanged -1.21; unfamiliar kinds: better than the old rule and than exchanged evidence, equal to the person's repair; confirmation `C4.believe` |
| C15 | A learner can learn from errors it dreams up itself to recognise which computation is missing | E11 `seer` against the same recogniser with exchanged dreams | the recognition is learned (2.1 bits on kinds left out), it does not help invention (+0.02 [-0.06, 0.12]); given up as a remedy for the present limit |
| C16 | Not the idea is missing but the experiments that would prove it | E11 `testing`, `more` | half true: chosen experiments raise the evidence for the right program fourfold; value in the next world unchanged |
| C17 | One world cannot separate a general idea from a description of that world; the next world should decide between several suspicions | E11 `carry` | not confirmed: -0.01 [-0.11, 0.10] against one tested idea |
| C18 | A learner with a fixed idea of noise is blind to surprise; estimating the noise from the evidence is a condition for invention | first look in 22 worlds, E11 `offered` with fixed and with estimated noise | supported on development worlds: on the same 44 worlds a person's program, offered alone, is accepted in 13 with fixed noise and in 20 with estimated noise |
| C7 | What an improver learns on cheap learners carries over to learners it never saw | E9 I0-I3 | defined |

## 2. Generated autonomously by the system

Written by the program itself: `runs/E3.surprise.*.json`, `runs/E3.life.*.json` (invented programs with their evidence) and `runs/E8.*.json`, `runs/E9.*.json` (edits of learners and of improvers). A readable extract will be produced from those records by the report script, never by hand.
