# What the interventions actually changed

[Unchanged recordings](https://github.com/fnstggl/agentrs/commit/2c574c25ed9bd679dde4c2dcc74b4fccffb27bde) · [Reconstruction](../lab/constrained_merge.py) · [All alternative witnesses](unique.jsonl) · [Table](summary.json)

This is a post-hoc challenge on the same recorded development histories. No new purchases or tuning of the tested system. Each of four known behaviors had sixteen input draws. A case is exact if the inferred machine gives the target response on every finite word.

| Evidence | Greedy merge | Constrained pooled solver | One identifiable minimum-state behavior |
| --- | ---: | ---: | ---: |
| Passive 16 | 28/64 | 55/64 | 55/64 |
| Active 16 | 33/64 | 64/64 | 64/64 |
| Active then passive to 32 | 54/64 | 64/64 | 64/64 |

The constrained cold solver gets only input and output traces and alphabet size. It has no arithmetic operations, learned gates, true state count, hidden registers or partial solution from the live editor. Unlike a greedy merge, it can undo an early guess that later proves inconsistent. Search used at most six states and 20,000 search nodes. The observed active search took 2.243 process CPU seconds summed across changed cases versus 2.503 for the live procedure with buying. Scope differs. No equal all-in speed claim.

There are nine passive transcripts for which two smallest machines with different future responses fit all observations perfectly. All eight passive failures of the original method lie in those nine. On the ninth, the original happened to return the correct behavior. None of the 64 active transcripts admits two different minimum-state behaviors in this check. The active learner answers correctly by collecting enough information that a separate solver can reconstruct the answer. A hidden carry calculation is not necessary to do so. Four fixed probes chosen post-hoc were sufficient in the earlier check. No attribution to a learned buyer, transfer advantage or lead over a strong restart.

## How the ambiguity test works

Construct a tree of observed prefixes. Every prefix maps to a state. All traces reaching the same state and taking the same action must give the same response and reach the same next state. Reject assignments inconsistent on any shared observed suffix. Start with one state and grow the permitted number one at a time. For unresolved destinations try each existing state and one new state if capacity remains. The remaining unused names are equivalent up to relabeling. At the first feasible size, search for any second, behaviorally different solution. Distinguish machines by breadth-first search on reachable pairs. A shared prefix with different outgoing responses supplies a counterexample. Each counterexample must distinguish two machines that replay every training response exactly.

At a completed partial assignment, try changing each unobserved output or destination. At minimum size every state is reachable and distinct. A missing output can always be flipped. If an undetermined destination can be sent to a different state, some continuation must distinguish their behaviors or the states could have been merged. No conclusion about larger machines is implied. The second search was limited to 50,000 nodes per case, the largest used 33,438 and none was censored. All results conditional on noiseless resettable machines and this alphabet.

The first greedy and constrained runs used merge_transducer.py and first_merge.txt (original constrained_merge.py). The callback-added solver preserves the original first-solution path. The uniqueness run used first_audit.txt, now parameterized on alphabet size in uniqueness.py for testing. Reproduce from evidence with python -m residuals.ordinary, python -m residuals.constrained, python -m residuals.uniqueness and python -m residuals.findings. Timings vary. Tests check both solvers against all 256 binary two-state transducers and check the uniqueness classifier against direct enumeration on three observation schedules. See all_tests.txt for the 110 selected checks.

Decision unchanged. Retire this source. On any successor measure ambiguity and pooled solvability before spending a full trial. Disqualify tests with a ceiling restart as evidence for G2. Retain this generic solver as an independent control where applicable.
