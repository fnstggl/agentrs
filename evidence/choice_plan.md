# Can the learner condition a purchase on the observed change?

[C05 failure](pilot.md) · [C06 model](lab/simulate.py) · [C07 bounded search](lab/plan.py) · [Tickets](TICKETS.md)

Development only. No external teaching, human comparison or G1 result.

The frozen two-command buyer purchased the reading even when useless. It may be difficult to learn the value of a specific reply from an episode-level reward. Test a procedure with two changes. Preserve the identity of each item across time when aggregating its evidence. Assign credit for a proposed action by comparing the net return of continuing from that state with committing immediately. The outcome of interest is whether the learner buys if and only if the information can repay its cost. A selector of a fixed signed-projection reader remains a restricted control.

## C06 and C07

The learned approximation starts from the shared GRU. It estimates the distribution of each press's visible changes from adjacent public observations and bootstraps the three forecast heads using trajectories. Draw one member and one actuator map per path and keep them throughout. Enumerate both possible readings of the goal lamp with predicted probabilities. This deliberately leaves other lamps missing and assumes additive switch effects. It should not be trusted by default on nonlinear couplings. No simulator calls during imagination. Instrumentation tests use real developmental transitions and force a known stochastic tree, with both paths and all branch expansions charged.

The contingent planner pools identical visible outcomes before choosing a new action, retains immediate commitment and searches at most eight paid commands per node to depth three by default. Small exact dynamics tests use an explicitly supplied evaluator-only codebook to test planning independently of learned model error. Exact and learned mode are separate. A public signed-projection marginal-utility control is retained. The codebook never trains the agent. Search parity establishes correct backup under supplied dynamics, not a gain from learning.

## C08 decision

Use within-source practice on direct and secretly permuted buttons. Freeze prices before held-out evaluation. Compare predictions for all legal commands against immediate commitment, then isolate the final choice between buying and stopping. No extra reward for producing a comparison. A paid press shows the actual changed setting. A paid sample reveals the lamp. Both the investigator and the strongest blind comparison use the same deterministic supplied reader and the same two moves.

The estimand is the sign of *expected* incremental net return given a public history. Evaluate it by crossing both equally likely hidden drivers of each identical public state and averaging realized net returns before taking the sign. Do not give these pairs or driver labels to training. On the direct task a useful measurement fixes a wrong initial guess in one twin and ties in the other. A useless measurement ties in both. Thus for prices between 0 and .5 the expected sign is identifiable, but guessing 'non-positive' already maximizes single-recipient sign accuracy under the balanced prior. Report the single-recipient diagnostic separately. A perfect expected decision cannot exceed that bound in expectation. A matched test for making better decisions must also show higher realized net return.

Use eight independent histories. For each, assess 32 new starts with all six rotations and both hidden drivers for the same selected press. Use sample prices .03, .21 and .48 at evaluation, equal weight, with .52 as a stop control. Require positive paired lower 95% bootstrap bounds across histories for expected sign accuracy over the best constant and realized net return over always measuring at the first three prices pooled. Check a buyer-only shifted reply, a shuffled advantage control and the engineered marginal policy. If the sign fails hold C08. If it passes, test the same mechanism through live multi-step branches and the stronger controls. The two-move setting alone cannot pass G1.
