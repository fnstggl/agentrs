# Preregistration: do discoveries make later discoveries possible, generation after generation?

Draft of 2026-12-27 08:47 UTC, registered with the commit that removes this word from the title. Known: development worlds 0 and 1 in full, world 2 with half the experience. Confirmatory: worlds 1001 to 1008, none generated.

**World (`swm2.investigation.ladder`).** Four levels with four hidden mechanisms each. A mechanism of level g+1 applies one mechanism of level g to the output of another, so the number of operations doubles: 2, 4, 8, 16. Stage g of the experience holds 32 tasks (128 rows, 25% with something else entirely); every task contains one mechanism of level g. Nobody is told levels, mechanisms or their number.

**Improver.** A fixed search procedure and the memory it searches with. From a stage of tasks it produces the next memory. I0 has no discoveries, I1 to I3 have those of one, two and three stages. *Only the memory changes between generations; the procedure, the storing rule, the levels and their order are written by Claude.*

| Lineage | Searches stage g with | Role |
|---|---|---|
| recursive | memory of all earlier stages (the 12 with the largest total gain, each supported by at least two tasks) | the mechanism under test |
| ancestor | 14 random computations of two operations, new ones at every stage; goes through the same tasks again with fresh random tools until it has looked at as many candidates as `recursive` at that stage | improvement switched off, same procedure, at least equal computation |
| first | memory of stage 1 at every later stage | improvement stopped after one generation; equal computation as for `ancestor` |
| unrelated | memory of another ladder at the same stage | shows that size and depth of the tools are not enough; equal computation as for `ancestor` |
| flat world | every level built from parts nobody met | nothing may be gained; a gain betrays a leak |

**Learners.** After the last stage a learner receives 20 stored computations and solves fresh tasks from 48 rows: levels 1 to 4 (16 tasks each) and `new 3`, `new 4`: mechanisms made of known parts in pairs that no task of the experience held. Opponents without any memory solve the same tasks: `exhaustive` (every pair of all 106 computations of two operations, two turns, first 8 tasks, levels 2 to 4) and `conventional` (ridge, kernel ridge, Gaussian process, nearest neighbours, forest, boosting; method and strength chosen by 5-fold error for every task).

**Improvers as improvers.** I0 to I3 receive the same stage of tasks and an empty store; only what they discover there is counted. Generation g against g-1 on level g+1. The latest runs first; every earlier one repeats the tasks with fresh random tools until it has looked at least as many candidates as all later ones. A task seen twice is not support from two tasks.

**Counting.** The records keep every stored computation as text. The claim code counts the discoveries itself (same behaviour as a hidden mechanism, correlation above 0.95 on probe rows) and refuses a record whose stated number differs (R000008/F24).

**What the ancestor could do with more.** Level 2 is one computation of two operations inside another, so a search over all pairs of the 106 would find it, at about 3 million candidates per task instead of 0.15 million; levels 3 and 4 are outside every list that can be searched here. The claim is therefore "at equal computation", and level 2 alone would not carry it.

**Unit.** World (8), 95% t interval over worlds. Code: `evidence.claim_descendants`, `claim_producers`, `claim_learners`. SUPPORTED: interval above 0 and mean at least the margin; UNSUPPORTED: upper end below the margin; else INCONCLUSIVE.

| Claim | Measure | Margin | Expectation |
|---|---|---|---|
| descendants discover what the frozen ancestor cannot (at equal computation) | share of the mechanisms of levels 2 to 4 found, recursive minus ancestor; here and in the next two rows a world where the rival saw fewer candidates counts at most as 0 | 0.25 | SUPPORTED |
| improvement goes on after the first generation | levels 3 and 4, recursive minus first | 0.25 | SUPPORTED |
| needs the discoveries of its own ladder | levels 2 to 4, recursive minus unrelated | 0.25 | SUPPORTED |
| nothing to gain without reusable parts | flat world, levels 2 to 4; whole interval below the margin | 0.25 | SUPPORTED |
| every generation makes better tools from the same experience | smallest step I1-I0, I2-I1, I3-I2 on its own level | 0.25 | SUPPORTED |
| learners with the last tools beat all others on level 4 | mean log independent loss against the best of the five others | 0.3 | SUPPORTED |
| tools serve combinations of level 4 never practised | the same on `new 4` (four others) | 0.3 | open: solved in world 1, not in worlds 0 and 2 |

**What a positive result means.** A learner whose later discoveries rest on its earlier ones reaches structure that the same procedure does not reach with more computation. That is improvement over generations *of the memory*. It is close to known library learning (e.g. DreamCoder) and no new principle.

**What it does not mean.** The improver does not change its own procedure. The curriculum (one level per stage, in the right order) is given, and the worlds are built from such ladders on purpose; the flat worlds show what remains without that structure. No network is trained. Nothing here says that generations speed up: cost per stage is reported.

**Development results that shaped this text.** Discoveries per level (of 4). World 0 (learners with 12 tools): recursive 4,4,4,4; ancestor 4,1,0,0; first 4,4,0,0; unrelated 4,0,0,0. World 1 (20 tools): recursive 4,4,4,3; ancestor 4,0,0,0; first 4,4,0,0; unrelated 4,0,0,0; one of four level 2 mechanisms of its flat world was found by chance. **World 2 with 16 instead of 32 tasks per stage: recursive 3,2,0,0** - with too little experience the chain breaks at the first gap and does not recover. The registered worlds use 32 tasks; how often the chain breaks there is part of the result. Equal computation and the recount were added after world 1, before any registered world.

## Amendment 1 (2026-12-27 09:51 UTC, before any registered world): after an independent check (`VERIFICATION.md`, V2)

- **Learner claims:** they averaged level 3 and level 4. On level 3 the learner with `first`'s tools is as good (development: -2.74 against -2.85, and better by 0.09 in world 1), because a search over pairs of tools gains one level for free. The average would have hidden that. The claims now concern level 4 only; levels 3 and `new 3` are reported, and no lead is expected there.
- **Equal computation** now also for `first` and `unrelated` (before: 21% of the candidates of `recursive` in stages 3 and 4 of world 1).
- **By construction:** the pair step of the search (one tool inside another) is the same operation that builds the next level of the world. That an improver without level g tools cannot reach level g+2 is therefore close to certain here. What the experiment tests is whether the chain of own discoveries really holds over four levels with noisy tasks, a fixed memory size and no hint about the levels, and whether the tools then serve new tasks.
- The prior-rejection experiment uses the memories of these same worlds; the two sets of results are not independent of each other.
