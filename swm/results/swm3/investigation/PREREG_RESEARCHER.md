# Preregistration: the learned research loop on real training problems (milestones 1 and 2)

Written 2026-12-27 after the development run seed 0 of arm `full` and before any run of seeds 1-6. What seed 0 showed is written down here because it shaped the expectations, not the test.

**Object.** `nested.Researcher` (48 wide) runs two short trials on copies of a small network, observes them and the running training, and writes a stateful 12-number learning rule every 8 steps. It practises on 960 sets of problems with a gradient through its own trials and through training. Judged on fresh networks, held-out tables and held-out mechanisms, larger, deeper and longer-trained than in practice, at equal total numbers of training steps.

**Units.** Seeds 1-6. Each seed has its own practice stream and its own 16 sets of 12 unseen problems (salt 300 + seed), shared by all arms and opponents of that seed.

**Claims** (all: relative loss reduction, 95% t interval over seeds, margin 0.01; SUPPORTED / UNSUPPORTED / INCONCLUSIVE as in `evidence.verdict`):

1. *constructed algorithms beat the best fixed rule*: `full` against the best of nine opponents, picked per seed with knowledge of the result: seven AdamW rates, the best of 250 searched universal rules, and conventional tuning per problem (two rules tried for 8 steps each, the better one used; the pair chosen on practice problems).
2. *prior experience transfers*: `full` after 960 practice steps against the same researcher before practice.
3. *observation is needed*: against `blind` (same practice, sees nothing).
4. *separate trials pay for themselves*: against `notrial` (the steps of the trials go into training).
5. *chosen trials beat random trials*: against `chance`.

**Development result, seed 0.** Unseen loss 0.919 before practice, 0.845 after; best opponent then 0.899 (without conventional tuning per problem). Interventions on the finished researcher: observations of another problem 0.848, random trials 0.843, fixed trials 0.844. **Expectation: claims 1 and 2 hold, claims 4 and 5 fail, claim 3 is doubtful.** If 3 to 5 fail, what was learned is a good schedule and not an investigation, and the next step is to find out why observations do not pay (are they uninformative, unreadable, or not worth their steps?), not to call it research.
