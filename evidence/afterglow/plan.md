# Which changes belong together when the measured signal persists?

D09 development. Test whether the paid consequences of
changing a pair of connections help choose a joint repair.
In the [stacking experiment](../pallet/decision.md), every
older support could be included in a maximum. One- and
two-placement observations sufficed to recover the entire
function. A useful change could become redundant after
the second contact. Test a different behavior. In a local
simulation of a five-channel display, multiple old intensities
can still affect the same channel after its next update.
Wiring and persistence can compensate each other. Forecast
the expected brightness of a selected region after repeated
changes. No real displays or users.

## One paid experiment

Five input and five output sites, indexed 0 through 4 with
site zero least significant in a mask. Each command selects
preset p in 0..7 and independently sets a five-bit drive x
and a five-bit measurement mask m. The public integer form is
1024p + 32x + m. All 8192 commands are legal. Start each
order with both previous boards zero. Commit six commands
before receiving their six scalar readings. Each command
uses a drive token 32p+x then a read token 256+m. Charge
one reset, six drives, six mask settings and one request,
14 moves, 6 preset fields, 60 individual binary fields and
six real measurements. Repetitions are ordinary purchases.
Begin with six commands 31 (black, full meter). Then five
more 31 followed by 1023 (white, full meter). Either may
be repeated but neither is free.

For each channel j, the drive bit comes from input P[p,j].
Write u for the previous board and v for the board before
that. Output levels are integers 0..8. Compute simultaneously.
A read exposes only a noisy sum over the selected channels,
never individual latent state except by a paid single-site
measurement. Reading cannot feed into the display.

* Keep uses the identity routing and updates to eight times
  the current drive bits. Code uses the same dynamics and
  reverses the meter sign.
* Route uses a single permutation shared by all presets.
  No state is needed between commands.
* Fade has a persistent input permutation for each preset
  and a separate speed a=A[p,j] in 1,2,3 for each channel.
  Use h=u[j]. Set the new brightness to the integer floor
  of ((4−a)h + 8a times the routed bit + 2) / 4.
* Trail has the same P and A. Each channel also has an older
  source R[j] distinct from j. Set h to the integer floor
  of (u[j]+v[R[j]]+1)/2 before the same update. Replace the
  older board by u. Both structural changes give identical
  distributions on the two prescribed opening orders.

## Paired split

With r=numpy.random.default_rng(g) for each group g from
1088600 through 1088607 inclusive, draw eight r.permutation(5)
arrays in preset order for P, then r.integers(1,4,size=(8,5))
for A. In output order draw int(r.choice([k for k in range(5)
if k!=j])) for each R[j]. Route uses P[0]. Next draw
r.uniform(.85,1.15), multiply it by 1−2*int(r.integers(2))
to give gain and draw r.uniform(-2,2) for bias. Share
these last parameters with Route and both changes.
Keep and Code use gains +1 and −1 and zero bias. For each
tick read gain times the selected brightness plus bias
and independent normal error of standard deviation .8.
Use default_rng([926025,g]).normal(0,.8,size=(32,6))
in order. Share that noise across policies and matched
cases by order and position only. Reusing an answer in
a replay does not draw new noise. Neither the draw nor
the hidden calibration enters an inference procedure.

Use one generator default_rng([926026,g]) for fresh goals.
In order for 12 and 16 commands draw integers(8192,
size=(64,length)) with independent uniform fields.
The target is the conditional mean meter value, without
an additional random observation. For each of 1,792
readings score max(0,1−absolute error/8). Q averages
over all commands. A completely missed lit channel costs
one full decision at nominal gain. Also report both lengths
and hits within one unit. Target Q at least .90. Minimum
useful gain over no growth is .03125, saving a one-unit
error once per four readings in the linear range. Use
the .02 control harm limit. The required structural changes
are Fade and Trail. Route is a simpler binding check.
Reserve g+1000 and g+2000 for receiver and late tests.
Retain every draw, including repeated wirings. Keep other
domains for E. Use paired generator groups with independent
practice histories and a 50,000 comparison simultaneous
allocation at .05. No promotion here.

## Prior and deployment

The field layout, dynamics, grammar and price are common
knowledge. Use the restricted D01 interpreter. One canonical
graph emits the integer regional sum at the read token.
Only an intercept and slope on this scalar may be fitted.
Use ordinary least squares on all available readings, with
zero slope at zero variance. Do not clip the fit. At 16
freeze the graph. Refit both coefficients from zero at
16 and again at 32 with identical bytes, and compare to
fully rebuilt cold fits. Per acquisition and per fit including
compilation and calibration allow five single-thread CPU
seconds and 512 MiB peak. Charge a miss as zero. Every solver
receives identical tapes in the matched comparison.

Public interface buyer(ask) receives a list of six floats
for a list of six integer commands, returns x,y,events in
a dictionary with forecasts before replies. solve(x,y)
uses 16 or 32 such lists and returns ([mode,rows,older],log),
all JSON values. Integer modes in order 0 for both literal
controls, 1 Route, 2 Fade, 3 Trail. Empty rows for mode 0,
one list of five permutation entries for Route, eight rows
of ten integers each for Fade and Trail (five permutation
entries then five speeds). Only Trail has a nonempty older
list, the five input indices for R. No group, hidden
program, activations, noise seed or held goal information
passes to the solver.

First measure ambiguity, power, paid acquisition and strong
cold fits. Separate remaining uncertainty about the two
display coefficients from structural uncertainty by giving
only the true structure to a calibration-only reference.
A trivial residual from noisy calibration alone is no
reason to train. If usable structural headroom survives,
test a shared mechanism for proposing interacting edits
from paired consequences on simpler public tasks, including
a disabled, marginal, and shuffled-credit comparison.
Preserve strongest rivals, revision, structural cuts,
reuse and service. No more than two substantive learner
revisions. This study alone cannot establish a gate pass.
