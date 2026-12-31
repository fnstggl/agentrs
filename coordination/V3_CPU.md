# V3 checkpoint of the CPU worker (read with v3/CONTRACT.md on every start, resume and compaction; written 23:31 UTC 2026-12-30)

- **Contract:** commit `7be91ded8faa070829967f34deea04cdd273cc73`, digest `b5bc32016ba450da13cde7dbeae70da40f490240ac2e1b4bf5b1c45f70181be7`, role `cpu`, branch `claude/great-ptolemy-vzat1v`; checked by `pins.preflight()` in every launcher and reader.
- **Question:** why does the learner gain too little from further evidence, and which mechanism removes that? Everything older: `swm/results/swm3/investigation/FAILURE_LEDGER.md` (V-numbers).

**What stands**
- *Within one problem* (V61, V72, V107): positive learning with declining relative performance; new labels change the graph for the better (+.205 [.092, .319] at equal work), the carried state is worth nothing: **plain restart is the default**.
- *Over problems, hidden operations:* words from nothing (V91, V80), words inside words (V94), makers of operations (V100): all registered and verified, each narrowed by the check; **every lead over the strongest conventional learner falls after 24 to 128 labels**.
- *Physics formulas:* the exact chance of the labels (`readers.py`) decides more than any memory (V105, V108). A language from own finds (`chains.py`, V106) leads the six-part conventional learner on 27 new orderings by +.018, +.054, +.094, +.103 at 16, 32, 64, 128 labels, **growing from 16 to 64**, over alien finds +.045 to +.068, level with a person's language. One graph locked at 16: no credit (V108, twice verified).
- **More finds (V109):** small gain at 16 to 64 labels up to 16 finds, none at 128.
- **A flexible function beside the theory, on the columns it names (V110; registered on 50 laws of other sources, verified, cut; `mend.py` closed form):** lead over the six conventional parts -.041, +.041, +.073, +.085 at 16, 32, 64, 128 labels, rising relative performance from 32 on, **without experience as well**. Sum over plain average +.010 [.003, .017] at 128, level in practice.
- **A language from own finds in physics helps on other sources (V111):** over plain columns +.052, over alien +.040 at 64; as good as a hand-written one; nothing at 128 once both have the flexible part. **Rival to beat: corrected plain columns.**
- **Experience with formulas is a step (V113, V114, practice, `direct.py`):** a language from 4 problems of 32 paid labels is as good as from 28 or from 28,672 labels; an alien school gets two thirds. In a whole life beside six conventional parts it is worth +.006 [-.011, .023]; learned trust helps every arm (+.035).
- **Operations kept or free on two found parts (V112): dropped.** Registered on other sources: kept over free -.005 [-.010, -.001], told ones +.001, free ones +.002 at 128.
- *Limit now:* laws that multiply by something signed: the *joining of two parts* is missing. Told the parts, not the operation, a free function takes a large part of the gap (`DESIGN_PLANES.md`).
- *Controls:* never random curves (they do harm): plain columns (*line*) and alien memory; plain sums under the same reader belong into every rival.

**Running**
- **Registered:** `runs/ages1` (`ages.py`, `DESIGN_AGES.md`, salt `key_a1`, clone `a_clone`): early language frozen, or learned on? Read once when 192 `ask-*.pt` are there.
- `runs/asks_p1` (practice, `asking.py`, `DESIGN_ASKS.md`): do own theories ask better questions?

**Open with the GPU worker**
- BOOK1 and NESTED2: judge their answers once (`formulas_packet.py judge`, `deployment.py judge`), then publish the private files (`b1_private`, `n2_private`). Until then nothing by formula.
- The fork (F141 to F163): `regrade.py fork EXPORT` against `FORK57_expected.json`; patch in `fork57_F161.patch`; writer weights are only there. V2, C1, C3, D1, T1 wait for answers.

**Next:** read both; own questions (if they hold) into the closed test; no more languages of curves. Poll both branches at least every 30 minutes.
