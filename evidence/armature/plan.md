# D09 mechanical calibration • can search discover a coupling before commit?

[The ledger screen](../bookflow/decision.md) left no room at 32. That
control can decompose the behavior into flags and addresses independently.
A different capability is recovering interacting local coordinate systems
from the motions of an instrument tip. A rotation at one hinge changes
the effect of all more distal hinges. The disputed algorithmic question
remains whether search can learn to generate and preserve an executable
multi-step binding that an existing projection misses. Try to falsify
headroom before training, with all single-motor and mixed tests legal.

## Public interface and pilot split

Six motors. A command is one positive pulse numbered 0..5 or a negative
pulse numbered 6..11. Each purchase starts at rest, takes six commands
and returns the initial position followed by a 3D position after each
pulse. Use integers, no noise. Count a reset, six pulses, seven vector
readings and 21 scalars. No motor identity is hidden from observation.
For training and inference, no labels for individual joints, directions,
geometry, engagement, class, group, probe utility or correct programs.

For blocks 0..7 only, use Random(6127351+h). Give the two changed twins
and both controls the same known old six-link chain. Its motors drive
their own joint in order, with no lost motion. The old chain and
replacement each get independent local signed axes, sampled uniformly
from −3..−1 and 1..3 excluding the preceding unsigned axis. Each link
is an independent nonzero vector with integer components in −4..4,
drawn by rejection. The replacement uses paired drives corresponding
to consecutive pairs around a random cyclic permutation of the six
motors. Shuffle these six pairs among joints. All drive coefficients
are positive. These public restrictions go to the conventional solver.
Include all draws. Reservation for learning, if viable, starts at
block 100. No pilot tuning claims or confirmation.

* Crossed drives. Each pulse advances both driven joints by a quarter
  turn in that direction. No knowledge of the new geometry or drives.
* Lost motion. Same geometry, but three uniformly chosen joints have
  play. The first pulse reversing that joint's last driven direction
  takes up slack. It does not turn the joint. The initial drive engages
  immediately in either direction.
* Keep the old chain and camera. Move only the camera in the recoding
  control. The camera is an additive integer translation, each coordinate
  in −10..10. Each changed pair shares one camera translation.

All chains use the existing [D01 nodes](compile.md) to deploy one
program. The only D06 output mapping after each independent fit is
a constant 3D translation derived from measured rest position minus
the freshly executed program's rest prediction. It cannot change a
displacement or a rotation. Test on 128 fresh random 12-pulse motions
per block shared by all methods. Primary quality is the fraction
of final positions within one grid unit on every axis. Count exact
points and complete trajectories separately. A useful improvement
over the original calibration is at least two additional usable tips
per hundred motions. This is a local simulation, no robot deployment.

## Acquisition and competitors

All eight first purchases use positive pulses only, giving the same
initial transcript to both changed twins. First command each motor
six times in isolation, then two independent positive mixtures. Buy
eight further reset motions before freezing, with all twelve commands
available. After freezing allow 16 more passive six-pulse motions,
then refit translation from reset. Compare genuine reconstructions
on all 32 observations, including the original prior. Retain simple
cases, invisible joints, failures and still compatible alternatives.
A cycle returning to the same motor counts may expose lost motion.
Show whether the starting graph maps any such histories to the same
readout input despite different endpoint requirements.

Start with coverage, random and adaptive disagreement where available,
a fixed direct-drive library, the old program, a variable-projection
beam and an independent algebraic challenge. Specialized inversion of
the known coupling constraints is an incumbent when practical. The
host reference gives only a representability diagnostic. Log failures
to find a fit as search failures. Report the best known bounds when
enumeration is unavailable. Do not manufacture superiority from an
arbitrary solver cutoff. Report measured and excess work separately.

If there is room, learn a search controller from counterfactual motion
errors on simpler mechanisms. Preserve the supplied transforms as
engineering. Test learned generation against the same grammar with a
uniform score, residual-only search, a delayed-utility ablation, fresh
beam and the strongest alternative. Otherwise retire the source for
superiority and identify the specific shortcut. No new stage from
this development pilot.
