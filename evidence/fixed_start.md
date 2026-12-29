# Fixed starting state

The original mixture is frozen on 96 groups from mix_train.npz. Only a
residual update rule is trained on the later 12, 20 and 32 label states
of a separate 96-group practice set. Compare 8 versus 96 diverse update
groups (balanced for memory availability) at the same number of updates
and the same initial predictor. Test if gains survive fixing the first
eight examples, and compare against the full frozen predictor applied
to all observations, a matched updater without recurrent state, and
severing the residual by giving it a paired task's observations.
Use identical actual fits. No training at eight labels for this update.

Test once on the fourth set of functions, 80 groups, peer-only test
alignment, unchanged, A, B and changed readout. All acquisitions are
fixed outside lots. The mean across three starts is paired by donor.
Require exact initial equality, positive lower 95% bounds for gains over
the eight-group and frozen rules at 32, and no worse mean over the three
later checkpoints. Require separate positive lower bounds against the
current-state-only updater and crossed updates for recurrent credit.
This is a check on the trained revision procedure conditional on a shared
prior, not a measure of learning from scratch.
