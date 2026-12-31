# Phase and waypoint readback

Use the project environment at the evidence root. The full check needs
the 40 parameter snapshots from `survey.train` in its standard checkpoint
layout. Regenerate the live and scramble groups 0 through 7 if those
snapshots are absent. No training update is performed here.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/work/.cache/survey-deps:$PWD"
python -B -m unittest survey.review.test_waypoint_readback
python -B -m survey.review.read_phase | cmp - survey/review/read_phase.json
python -B -m survey.review.read_waypoint --weights work/.cache/survey/learn | cmp - survey/review/read_waypoint.json
```

Without `--weights`, the last command checks the logs, programs and
grades conditional on the archived losses and fills, recording
`forward=false`. The full run requires the files and checks each weight
digest against training and every recorded use. The code shares the
earlier independent survey arithmetic and readers.

## What reproduced

* Phase has 400 eligible programs, 600 readouts and zero paid misses.
  Local consistency, control precedence, supplied evidence order, beam
  widths, branch counts, mass totals, costs, payloads, predictions and
  grades agree on all five schedules. The 64 fits with pruning dropped
  79,824 branch instances. On Rival's own orders all 80 program bytes
  match the previous solutions. No relative phases needed integration.
  The native continuous sampling and moment estimates are inputs.
* A separate finite transducer calculation refines states indexed by
  description, previous bit and saved bit, testing both values of the
  new bit and both direction branches. Initialization sets both old
  bits to the launch bit and requires a change for the first active
  move. Two distinct reference indices can always be separated by
  independently labeling their visits. This gives the same reference
  partition as symbolic indices before identifying repeated sites.
  Among 36 descriptions, twelve share one class and 24 are singletons.
* On 400 fitted prefixes there were 240 compact decisions and 160
  structural searches. Signed unions regenerated all 847 compatible
  proposals, including alias multiplicities across paid paths, with
  646 distinct neural inputs after within-prefix sharing. The logged
  component orientations were inputs. Fourier autocorrelation and a dense
  solve check their quadratic scores and projected signs. A second
  calculation uses the recorded separable arithmetic and SciPy Cholesky
  solve to check floating-point seals. No alternative search trajectories
  or gradient updates were reconstructed.
* Direct PyTorch functional operations using the saved weights reproduced
  all 800 network evaluations, or 32,300 signed input grids across the
  five checkpoints. The checker compares logits, four-mask losses, first
  minima and all fields. Observed signs used in ranking were oriented on
  the full prefix. The losses do not measure out-of-sample performance.
* All 4,000 artifacts are eligible under their recorded charges. The
  reader checks control precedence, matched code/fill swaps, deterministic
  uniform choices, fee addition, graph encoding, staged writes, fresh
  signs and all 6,000 readouts. It also checks the Rival repeat seals.
  Recorded telemetry and process isolation cannot be certified from
  archives. In `read_waypoint.json` the structural entries give summed
  hits, exact target reference counts and paid errors over eight cases.
  The law flag on a control checks kind alone.

## What the comparison isolates

Live and covariance selected the same code on 159 of 160 structural
searches. In the exception, Mesh group 452406 Lag at 16, live chose
[1,1,0,1] in place of [1,1,1,1]. This lost 78 hits with the neural fill
and 107 with the linear fill. On Rival orders both selectors recovered
the target code in all 32 decisions. At 16 the live fill lost 498 Lag
and 154 Run hits against the supplied covariance fill.

Strips gave a tied best live score and a wrong target code on every
structural search. These words have no turns. The first comparison
cannot distinguish previous from memory because both start at launch.
All later comparisons use the repeat branch. In addition, on a straight
run writing either previous or retaining memory at the first change
preserves the launch. Thus even Run [0,1,1,0] and keeping launch
[0,1,0,0] coincide there, regardless of the surface. Strict target
identity and predictive agreement are different measurements.
