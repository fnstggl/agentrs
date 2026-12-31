# How is the energy of a changing signal measured?

D09, exploratory. In the [marking study](../marking/decision.md)
a constructive decoder identifies every assignment. Even a perfect
second register cannot beat it. Test the cause of a different
failure of search. Can experience with *one* unknown projection
teach a procedure how to synthesize and fit two interacting signal
paths from the sum of their consequences? The public inputs control
the waveform. No observation isolates a sensor, an internal path
or its individual contribution. The nonlinear operation can precede
or follow the combination over time. A new readout can recalibrate
both contributions from a longer stream.

## Local test instrument

A simulator only. A frame is zero for silence or an integer 1..4096
whose value minus one encodes twelve simultaneous bipolar settings,
low bit first, 0 for −1 and 1 for +1. Any frame is legal.
Order eight successive frames from reset. Pay one reset, two
six-bit payloads with framing per frame and one request. Count
18 moves, eight scalar readings and 96 settings per order, including
repeated measurements. No intermediate feedback within a purchase.
First order all silent. Second order seven silent frames then 4096.
The remaining thirty orders are discretionary. The first two are
identical on structural twins. Scoring and local inference never
share hidden directions, generator keys, future noise or goal inputs.

For two different axes let p and q be the dot products of the
current frame with vectors u and v respectively. All prehistory is
zero. Let r and s be p and q delayed by d and e frames respectively.
The instrument returns b + a F + c G plus independent normal noise
of standard deviation 160 at each step.

* Keep uses F=p² and G=q² with u=(4,...,4) and v alternating
  4 and −4 starting at 4. Invert negates the calibrated display.
* Rebind changes both vectors. No memory.
* Window uses F=p²+r² and G=q²+s². A new delayed store is
  needed even when the current frame is silent.
* Motion uses F=(p−r)² and G=(q+s)². A delayed store of the
  squared projection alone cannot distinguish a sign reversal.
  After silence both changes give the same first response.

Use numpy default_rng(g). Draw a 2 by 12 matrix of integers from
−8 to 8 inclusive, then two distinct lags uniformly without
replacement in order from 1..4, then two gains independently
uniform from .65 to 1.35, a bias uniform from −240 to 240, and
a sign by 1−2*integers(2). Apply the sign to all three calibration
values for Rebind, Window and Motion. Keep uses the positive
convention, Invert its negative. Keep all draws. Noise from a
separate default_rng(g+1000000), order then tick, shared across
policies and twins. All conventional methods may use these priors.

## Screen before learning

Development groups 611300..611307, all five cases per group, one
generator and two structural rules. Use the same ordered paid data
for every competitor within each policy. Compare uniform bipolar,
isolated excitation with decay, and a feedback design maximizing
forecast disagreement over competing fitted paths. Also afford
optimized probes from a separate reader. Test no memory, starting
two projections, the known family via multistart nonlinear regression,
a more general pooled reconstruction and an oracle with true paths.
Include every corrected conventional competitor. Release one D01
at 16 and run a fresh allowed calibration at 16 and 32. Rebuild freely
at 32 separately. Use an isolated reader. Encode the two nonnegative
features as F+40000G with each at most 36864. Fit minimum-norm
least squares from scratch with an intercept on these features only.
Neither the input nor the time nor any alternative path reaches the
head. Use the existing D01 limits, no solution opcodes or
per-example tables. Cap each released fit and calibration at five
single-thread CPU seconds combined, 512 MiB resident including its
interpreter. Count cap failures as zero. Account separately for
training, acquisition, compilation, judging, restarts and audits.
Use the same acquisition cap per complete 32-order policy.

Grade the fraction of fresh scalar readings within 160 of their
noiseless mean. This tolerance equals one reading noise standard
deviation. Use 128 new orders of length 16 from default_rng(g+2000000).
The first 64 are independent uniform bipolar, the rest start that
way then at each tick after the first, copy the preceding frame
with probability .4, reverse it with probability .3, leave as drawn
otherwise. Draw all frames first, then the 64 by 15 uniforms.
Diagnostic absolute error, longer horizon, and service at .9.
A material improvement over no growth is 1/16, one more accurate
reading per fresh order. Each structural class at both deadlines
must improve on every competitor. Use paired groups for all effects,
two-sided 95 percent simultaneous Hoeffding bounds for at most
50,000 exploratory contrasts. Maintain the .02 harm bound and
require sham equivalence within .01. No promotion, confirmation
or external review from this pilot.

Before training try to falsify headroom and establish representability,
a legal separator, wrong answer sentinel, prices, approximate
uncertainty and cost. A known perfect capped solver ends superiority
on its design. Identify remaining uncertainty explicitly. Otherwise
test a learned optimizer for local projection and lag proposals
using only paid single-path returns against supplied-structure
and pooled search on this distribution. No transfer of answers.
Keep separate tests for lost structure, unfrozen repair, portable
edits with new projections and prices, and service cost. Reserve
611400..611407 for fresh recipients, 611500..611507 for late
revelation and disjoint practice. No downstream data.
