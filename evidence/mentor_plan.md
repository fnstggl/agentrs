# Does an update procedure teach a better successor?

[Earlier negative on stopping](teaching.md). This development test changes the underlying task to choosing an observation, and differentiates through the student's gradients over all four learning steps. Keep the evidence separate.

Inputs are the first experiment's practice histories 0..11. The parent trains on 0..5. A fresh updater learns from 6..8. A new linear question policy is then trained on 9..11. Every training example consists of the pre-purchase signals for each available measurement and the one-step refitted loss given its reply. No task metadata or grading labels at deployment. The editor uses the same nonlinear function of gradients, past moments and parameter values to train a 19-weight question policy and a 97-weight update rule. The outer training procedure is supplied. No claim of unbounded algorithm invention.

Four matched starts, 32 initial teaching updates, 16 per generation. Each generation trains either with its previous frozen self, a frozen original teacher or an ordinary optimizer. Same student initialization, states, example order, practice, memory and reset schedule. Also include the original, and an ordinary optimizer throughout. After every generation freeze the updater and separately use it to teach a fresh updater for 12 updates. Both directly and via this child, train fresh question policies for four steps from the same weights. The digests are fixed before measurement in mentor_lock.json.

Test on 64 fresh recipients, four per history. Reuse only the 16 operation banks from the four-purchase test. New random samples, left-nested compositions absent from acquisition practice, and a nonlinear relation among inputs on half the tasks. The histories are shared with the other evaluation, so this cannot be an independent replication of it. No new bank training or choice based on those results. The one-purchase solver freezes its initial set of signed wirings, chooses among all refined programs after the reply, and refits the readout. Every reply can be evaluated exactly, so one common evaluation covers all 88 choices per recipient. Test one live purchase per problem from a rotating third-generation child. Require agreement with the branch replay to 2e-5. Also compare maximum disagreement, leverage, their product, uniform random in expectation and a no-purchase baseline. Hindsight minimum is diagnostic.

Primary metric is MSE over 96 separate queries. For a positive teaching result require the third generation's child to improve on second, original, equally practised frozen and ordinary continuations, and ordinary initialization, in each start and with paired 95% lower bounds above zero across histories after averaging starts. Require changed purchases and improvement over fixed controls. Report direct teaching separately. At most evidence for this update procedure. No human comparison.

    python evidence/test_mentor.py
    python evidence/mentor_trial.py freeze question_dev > check.json
    python evidence/mentor_trial.py run question_dev {0..15} > mentor.jsonl
    python evidence/mentor_trial.py read mentor.jsonl
