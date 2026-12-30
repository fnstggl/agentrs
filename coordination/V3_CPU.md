# V3 checkpoint of the CPU worker (read with v3/CONTRACT.md on every start, resume and compaction; written 21:54 UTC 2026-12-30)

- **Contract:** commit `7be91ded8faa070829967f34deea04cdd273cc73`, digest `b5bc32016ba450da13cde7dbeae70da40f490240ac2e1b4bf5b1c45f70181be7`, role `cpu`, branch `claude/great-ptolemy-vzat1v`; checked by `pins.preflight()` in every launcher and reader.
- **Question:** why does the learner gain too little from further evidence, and which mechanism removes that? Everything older: `swm/results/swm3/investigation/FAILURE_LEDGER.md` (V-numbers).

**What stands**
- *Within one problem* (V61, V72, V107): positive learning with declining relative performance; new labels change the graph for the better (+.205 [.092, .319] at equal work), the carried state is worth nothing: **plain restart is the default**.
- *Over problems, hidden operations:* words from nothing (V91, V80), words inside words (V94), makers of operations (V100): all registered and verified, each narrowed by the check; **every lead over the strongest conventional learner falls after 24 to 128 labels**.
- *Physics formulas:* the exact chance of the labels (`readers.py`) decides more than any memory (V105, V108). A language from own finds (`chains.py`, V106) leads the six-part conventional learner on 27 new orderings by +.018, +.054, +.094, +.103 at 16, 32, 64, 128 labels, **growing from 16 to 64**, over alien finds +.045 to +.068, level with a person's language. One graph locked at 16: no credit (V108, twice verified).
- **More finds do not help more (V109, practice):** 28 as good as 4, 28 laws as 28 finds of four. Experience is worth +.08 over plain columns at 64 labels, nothing at 16 and 32.
- **A theory has to be told apart from its own error (V110, registered on 50 laws of other sources, checks under way; `correction.py`):** misfit was heard as blur. Theory plus a smooth function of its columns over *either .. or*: +.018 [.010, .025], +.027 [.017, .036] at 64, 128 labels, growing. **Lead over the six conventional parts -.041, +.041, +.073, +.085 at 16, 32, 64, 128: rising relative performance.** At 128 labels it makes experience superfluous against plain columns (+.009 [-.004, .022]).
- **Physics helps other sources (V111, registered):** own over alien finds +.046, +.044, +.040, +.024.
- **A language from paid labels alone (V113, practice, `direct.py`):** 28 problems of 32 labels (896) as good as 28 full finds (28,672).
- **Operations kept (V112, practice):** one law gained much, on 33 later laws nothing, told ones neither.
- *Limit now:* laws that multiply by something signed: the *joining of two parts* is missing. Told the parts, not the operation, a free function takes a large part of the gap (`DESIGN_PLANES.md`).
- *Controls:* never random curves (they do harm): plain columns (*line*) and alien memory; plain sums under the same reader belong into every rival.

**Running**
- Part D of `DESIGN_ELSEWHERE.md` (registered): `runs/else1_joined` by the clone at `5419ce537`; read once when 100 `joined-*.pt` are there: `elsewhere_joined.py judge e1_public.npz e1_private.npz runs/else1_joined runs/else1_answer/ELSE1_cpu.npz`; then publish the e1 files and the salt.
- Two independent checks of Parts A to C (programs; results).

**Open with the GPU worker**
- BOOK1 and NESTED2: judge their answers once (`formulas_packet.py judge`, `deployment.py judge`), then publish the private files (`b1_private`, `n2_private`). Until then nothing by formula.
- The fork (F141 to F163): `regrade.py fork EXPORT` against `FORK57_expected.json`; patch in `fork57_F161.patch`; writer weights are only there. V2, C1, C3, D1, T1 wait for answers.

**Next:** a life in which the language grows after every problem from paid labels alone, corrected theories, every label counted, against plain columns, alien lives and the conventional learner. Poll both branches at least every 30 minutes.
