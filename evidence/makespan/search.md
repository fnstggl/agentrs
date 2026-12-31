# Timing reconstruction on paid job batches

Use independent restarts at every fit, with exact simulations of
the two supplied timing hypotheses. Keep 32 uniformly sampled
initial assignments per law and track the strongest price fit after
512 and 8,192 attempted changes, then after at most three passes
comparing every single-type reassignment to every ordered pair.
A proposal draws a fresh ordered pair, changes one endpoint under
the distinct-machine constraint, or exchanges two assignments
with probabilities .4, .3, .3. Count ineffective moves. Cool from
600 to .05 geometrically. Metropolis acceptance applies to total
profile loss. Equal or lower loss always wins a move. Keep the
best model encountered regardless of later deterioration. Same
per-prefix moves and acceptance draws across laws for pairing.
Earlier and extended results compete separately. All proposals
are charged to the common suite. Preserve each phase's final
choice and the digests of every restart's summaries.

The additional buyer uses the three shared calibration questions
in [the feasibility design](pilot.md). Compare differences from
the opening with a constrained two-parameter meter under repetitions
of the same type. The Handoff and simultaneous profiles differ
in the number of ticks on ten jobs, 88 and 160 respectively. The
latter also retains serial and static alternatives. Pick the closer
profile, favoring simultaneous in a tie. At each further prefix
retain sixteen fits of that timing law, each after 1,024 moves and
one local pass. Keep distinct incidence structures under uniform
machine renaming and group exact output duplicates for the purpose
of voting. Add all six static fits. Score a common menu of 256
ten-job sequences, of which half repeat job types from a five-type
subset. Estimate relative weights by exponential profile loss at a
temperature equal to the median dynamic gap with floor 4. Use
weighted forecast variance and a small inverse-frequency bonus.
Commit the top two predictions and costs before the reply. This
policy has no direct access to goal identities, reservation states
or prices other than those it has paid for.

The independent conditional search can choose any legal probes,
knows the resource counts and can use its full separate work cap.
Include it on the orders for which it is defined. The ordinary
annealer gets the same evidence. All buyer experiments are development
only. Compare law selection, exact terminal counts, pair conflict
and directed incidence separately to distinguish poor kinetic
explanations from calibration errors and functional equivalence.
