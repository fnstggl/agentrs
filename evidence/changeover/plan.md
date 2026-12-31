# Can a learned state update travel without its fitted rates?

Early D09 development. The [editor](../aliases/decision.md) had
only two supplied relationship operations and independent flag
assignments on transfer. The useful part of the learned condition
had little reason to be common. Here the reusable thing is a
recipe for a **sequence** of machine settings. A new facility
uses the same underlying manufacturing recipes, with local job
numbers and rates. Unlike the last one-bit readout, the head
can use later data to improve three rates. Only the graph can
decide which previous job matters, when an adjustment occurs,
and how many adjustments to charge. This is a synthetic costing
study. No equipment control, external systems or real records.

## Public interface

There are ten job classes. A purchased run starts from rest, accepts
any list of zero through eight classes 0..9 including repetitions,
and reports a single noisy total. Count every reading, reset and
job token plus one terminal token. First buy an empty job list,
then [0,0]. Every strategy gets 16 purchases before freezing and
16 more for the second independent fit. The simulator returns no
timing vector, per-step values or latent settings. Goal quality
is the fraction of 128 new, longer jobs priced within 2.5 units
of the clean total, including equality. This is smaller than the
mean cost of one avoidable adjustment. Log absolute errors too.
Use the same target of 116 hits and a four-hit minimum useful
gain over no growth. Use each group once and pair all trials by
group and mechanism, never by job list. No confirmation here.

Start with a tally of jobs in three bins by class modulo three.
A control installation uses this tariff. A second reverses display
only. For a binding control reassign the ten classes to balanced
bins. The following two changes instead charge for actual setting
changes. Each uses three independent switches, initially off.
Each job can demand off, demand on, or make no request, independently
per switch. Draw the ten demands of a switch uniformly among
strings with each of the three values present at least twice.
Sample three different strings without replacement in order.
There is no supplied template of the three strings.

* Immediate. A request for a different value changes the setting
  and incurs the switch's price. No request leaves it as it was.
* Confirm. Only two consecutive demands for the same new value
  can change a setting. A silent job breaks the confirmation
  sequence for that switch, leaving the current setting alone.
  A request for the current value cancels a pending change.
  A confirmed change incurs the switch's price once.

Both changes agree on the two mandatory openings, including the
noisy report. The same three prices are used for the three control
bins. Draw independently from Uniform[1.5,5.5] and add one fixed
intercept from Uniform[8,12] per run. Apply a common display sign,
positive for Original, negative for Recode, fair otherwise. Add
independent Gaussian noise with standard deviation 0.25 to each
measured total. The evaluator uses a fresh noiseless goal. Provide
all priors, token prices and valid interventions to every rival.

## Locked boundaries

Use existing D01. Decode its final integer as three unsigned base
64 digits for the three event counts. Allow 0..40 per digit.
No digit may represent a class identifier, route into a library or
signal which readout to select. One frozen executable at 16.
Fit one intercept and three slopes by minimizing squared errors
plus 0.1 times the sum of squared deviations of the slopes from
3.5 times the sign of the measured empty cost. No intercept penalty.
Restart this deterministic limited fit at 16 and at 32. Check
paired histories which collapse under the starting counts. Permit
genuine competitors to re-open with all 32 under the same resource
limits. Check across calibration and order changes. Keep a separate
unrestricted diagnostic for the true update with the same head.

Eight feasibility groups 102300..102307. Python Random(g) drives
recipe rejection, reassigned bins, prices, intercept and sign
in this order. Random(g+400000) provides every measurement error,
shared across buyer arms and twins by reading index. The buyer
receives no setup key. Random(g+900000) drives the goal list.
Use 64 independent uniformly random schedules and 64 clustered
schedules of length 12..32. For the latter sample independent
job classes with replacement and run lengths one, two or three
uniformly until full, truncating the last run. Publish the exact
source before pilot outcomes. Transfer if attempted will assign
new local numbers by a public bijection on the catalog, keep
the recipe updates, resample all rates, change the display and
include unrelated donors. A flag for immediate versus confirmation
alone cannot encode the adjustment recipes. Withhold all triple
compositions from experience training.

## Feasibility vetoes

Verify expressibility, noise, a legal distinguishing intervention,
stopping on a known case and a useful combination of individually
ambiguous probes. Allow exhaustive single-switch libraries and
continuous fitting. Challenge with conventional deconvolution,
direct experiments that recover demands from subset sums, strong
multi-component search and restart. An eligible ceiling in either
changed law or budget retires superiority. Test whether later head
fits are effective at all on true structures. Retain negative
outcomes. If useful uncertainty remains, test a learned method for
combining new setting updates from experience on smaller schedules
and fewer simultaneous switches, with all competitive controls.
