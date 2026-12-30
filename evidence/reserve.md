# Preserve unresolved distinctions inside one graph

[Compiler](lab/reserve.py) · [Live step](lab/reserve_live.py) · [Assertions](test_reserve.py) · [Motivating error bound](pairing_switch_decision.md)

This is an implementation test on the existing D08 witness. No further allocation trials. No gate credit.

The thing to preserve is the ability to express two different future answers even if today's answers agree. Each surviving generated machine is minimized by its behavior on future inputs. Starting at reset, follow all four commands together. Create one new state for each distinct reachable tuple of machine states. A previously encountered tuple reuses its existing state. Discard all output labels and tuple identities. Export only the transitions. The existing fresh fitter then sees just that table and purchased input traces. No candidate scoring or graph search is available to it.

Within the class of deterministic machines preserving all candidates' output functions by static readout, this construction uses the minimum possible number of reachable states. If two tuples differ, at least one component is in two different states of a minimal machine. Some continuation distinguishes those states. Any deterministic graph merging them would give the same result after that continuation for both prefixes, contradicting preservation. The construction can still be exponentially large. The cap declines export on overflow and records rejection before further purchases. The simulation counter covers product edges, excluding minimization and some other costs. No efficiency claim.

## Executable check

The supplied edit grammar proposes two rules for a repeated command. One toggles and the other stays on. Both explain all earlier inputs. For each of four symbols the two smallest machines each require two states. Their combined graph requires three. A two-state cap rejects the proposal. The same three-state graph can fit either rule exactly after the new observation. Redirecting the edge for the repeated command into either of the earlier states removes exactly one of the two abilities. Restoring the edge restores both. The independent finite-machine comparator checks every reachable continuation.

On the existing held-out symbol the trained D08 buyer saw identical pre-reply exports, forecasts and choices on both cases. It bought the repeated command. Both clean readouts reproduced the correct behavior. Masking disagreement changed the purchase decision and one of the two readouts failed. A separate negative test drops the correct candidate before export. Even all length-three words cannot rescue that graph.

Run from evidence using python -m unittest test_reserve -v. The four checks cover mechanics only. The hypotheses come from a supplied generator, the reserves use a conventional product construction, and a restart given the same candidates can reproduce it exactly. This tackles irreversible collisions conditional on support. It does not solve missing proposals, sparse readout fitting or the required held-out advantage over restart.
