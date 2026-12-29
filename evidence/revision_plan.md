# Revising the operation and the wiring together

Follow-up to tied.md. Two separate tests, no pooled claims. Measure error on 96 new inputs after fitting a fresh affine readout. All conditions within a history use the same noise and queries. No private data. Pilot 901 only is excluded. Report paired percentile intervals resampling entire independent histories 5,000 times. Lower loss is better. No claim about human learning or descendant ability.

## 1. Revisable memory (revision.cjs, Node)

24 fresh independent histories numbered 100 through 123. Two pairs per bank, both nesting orders. Repeat with unchanged operations, a random signed shift of .12 to .48 in a split offset and the same magnitude in radians of rotation. These are matched stress tests. No change label or magnitude enters the learner.

Use the earlier 256 measured component responses. Compare the prior validation-selected representation to an alternative using residual fit penalized by complexity, with refined oblique splits and variable polynomial degree. Independently test six nonzero offsets of each estimated split, shared across all uses of that learned component. Search full wiring and offsets after each paid reply. Deployment uses one program. Fixed eight extra measurements. On live rows refit with no split movement and with old surfaces, hold initial program, erase state and rebuild, swap the replies used to select the program but refit with true responses, restore. Also run active frozen and old surfaces and greedy linear D-optimal with a revisable bank.

Primary for translation is positive paired 95% lower bound on freeze minus live MSE. Require the same for undoing the movement while retaining the selected wiring to credit a useful changed feature. Require same bound vs crossed selection and benefit vs the independent frozen active run. A robust remedy should stay within .01 MSE on unchanged tasks (lower bound freeze minus live above -.01). Treat rotation as an extrapolation test. Same example budget does not equal same compute. Compare directly with D-optimal at the same graph fit count. Show 0,1,2,4,8 purchases. Erasure is expected to be identical as the selector is recomputed on the support. No credit for state beyond evidence if it is.

## 2. Original Python episode replication (tied_inputs.py)

Use original practice recipe, controller training files and conventions, 12 fresh histories starting at 1690000 stride 2000. Four pairs each. Isolate the identical first eight inputs and replies, then break the false correlation on eight of 48 unlabeled offers. Require a live policy to agree with its full prefix and restored responses to recover the sequence. Refit initial, selected and crossed graphs on the same purchased replies. Include no-history full search from the resulting rows. Use the JS study criteria, held and crossed minus live positive lower bounds for useful structure. Compare against passive and D-optimal at exactly two purchases for active credit. Compare the trained linear stopping policy with disagreement threshold, nonlinear and the trained constant (two) on priced loss at .003 per label. Positive bounds vs all three required for stopping credit. Design using the policy's realized purchase counts is secondary. No direct comparison of absolute losses between engines.

From repository root with one CPU thread per process and paths as in README.md:

```sh
node evidence/revision.cjs run {100..123} > rev.jsonl
node evidence/revision.cjs read rev.jsonl
cat evidence/stop_train_?.jsonl > stop_train.jsonl
python evidence/tied_inputs.py stop_train.jsonl {0..11} > pytied.jsonl
python evidence/tied_inputs.py read pytied.jsonl
```
