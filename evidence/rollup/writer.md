# Reusing local credit while assembling larger programs

One proposal experiment after the [recovery study](practice.md).
The learner receives six columns and the paid replies. It does not
receive a recovered program, a target edit, its hidden site, a
case identifier, or the future logs. Training labels encode only the
effects of alternative proposals in a fitted context. In particular,
the original replacement is always a correct option when the
recovered expression verifies. A generator that saw that token
could trivially win this practice problem.

## Fit on short contexts

Encode each possible immediate proposal by the operator, a small
set of statistics of its output trajectory relative to the visible
target, and the corresponding statistics of its operands. Use
amplitudes, discrepancy after sign alignment, agreements, centered
and uncentered correlations, difference and lag associations. Sum
and absolute difference of operands enter for commutative operators,
ordered channels for subtraction. Share the same scorer across all
arity-correct actions and both structural classes. Use two rounds
of communication over shared input channels, with a no-message
control. The network has no tied channel identities. Normalize the
training targets within each slate by softmax of future hits divided
by four, and minimize cross entropy on verified nonempty lessons.
A rotation control uses the identical slates and shifted future
labels. Keep checkpoints at 0, 100, 1,000 and 10,000 attempted
investigations. Check interrupted training against one uninterrupted
run, including every model digest. No training on early pilot misses.

## Write from scratch

Test the trained procedure at the early prefix of every pilot case
and schedule. Start a forest containing every channel and one extra
copy. Balance the repeated index over draws. Generate 96 complete
expressions by reducing two current roots with an ordered binary
operation, or applying a single temporal operation to an eligible
root. A random schedule inserts two unary actions between reductions,
never directly wrapping another unary node. For comparability each
method uses the same eligibility, initial operands, schedule, and
noise. Recompute scores on the actual intermediate trajectories as
they are created. Sample by adding independent unit Gumbel noise
to scores divided by two. Do not pass on a completed expression
as a probe answer. Evaluate all 96 and choose by minimum paid
absolute error after orientation. Preserve duplicates, rejections,
first choices and a digest of every intermediate proposal forecast.

Compare zero logits, a correlation heuristic, untrained scores,
the two early checkpoints, final, no messages and shifted credit.
Also insert the generated programs into a separate copy of the
existing solver in place of the same number of initial alternatives.
Keep the unchanged, fresh and excess-work comparisons. Charge
generation, scoring, assembly, injected search, fit and application
separately. Supplying proposals can change later randomness and work,
so an improvement in that hybrid alone cannot show a causal effect
of any particular syntax. Measure direct coverage before search,
propagation through initial selection and actual graph quality after
clean refit. Observe which parents changed in response to guidance.
Test the unmodified solver with empty injection. In no case infer a
strict advantage on a comparison already at the ceiling. This is one
development investigation of failure at early proposal, limited by
a single practice history and the exposed example families.
