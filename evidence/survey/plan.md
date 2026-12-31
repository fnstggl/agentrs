# Can experience reconstruct a moving comparison from disconnected surveys?

D09 exploratory development. [Conditional tile prices](../phrases/plan.md)
admit complete recovery on the best 32 histories. Retire that screen.
There an interrogator could resolve every missing permission in
isolation. Here the observable is relative, and its reference point
changes while the instrument moves. A repeated local reading tells
nothing about the phase of a disconnected patch relative to another.
Can a learner infer those relations from spatial regularity, synthesize
a delayed reference, and apply both along a new path?

This is a local model of checking for changes of material along a
moving inspection path. No physical action. There is a repeating
two-dimensional piece of material with two surface classes. Think of
a strip tiled in both directions. A sensor compares the current site
to a previous site. It never discloses either absolute class, a pixel
picture or the mechanism used. A useful discovery would recover
temporal structure as well as spatial relationships. Giving the
correct comparison to the program and filling a field alone would
establish the narrower result of estimating a parameter.

## Public experiment

24 by 24 square lattice with periodic boundary. Integer addresses
0 to 575, row major, starting at the upper left. Launch on any site
and specify a complete path of 12 moves. Each move advances one
cell. East, south, west and north have command codes 0 through 3
respectively. The first two orders are stationary calibration, at
0 then 300 with twelve copies of the reserved code 4 each. These
orders give twelve identical readings of magnitude 1. Subsequent
orders allow arbitrary launches and moves 0 through 3 only. Each
order costs reset, launch, twelve moves and request, or 15 actions.
It returns twelve integers together. No mid-order observations.
The 16 and 32 budgets cost 240 and 480 actions. The latter includes
the former. One display sign applies to every reading.

There are five paired installations per development group.

* Flat gives 1 everywhere. Flip gives the same with reversed sign.
* Key gives 2 on a particular active direction, 1 otherwise.
* Lag compares the class at the new site after step t with the class
  at step max(0,t−2), where 0 is the launch.
* Run compares the new class with the class at the start of this
  straight segment, immediately before the first move of the current
  consecutive run of the same direction.

Both compare sensors give magnitude 1 on equal class and 2 otherwise.
Every group uses a common map for both. Commissioning cannot reveal
the distinction. A single move cannot distinguish the two mechanisms.
If the first step crosses a boundary, a step straight back gives
magnitude 1 for Lag and 2 for Run. This is a joint measurement.
Flat requires no edit. A single-color field aliases Flat at all prices.
Keep such draws and any other ambiguity. No redraws.

## Draws and controls

Use g = 452400 through 452407 without replacement. For each group
make a NumPy default_rng(g). Draw 24 by 24 independent standard normals
in row-major order and use scipy.ndimage.gaussian_filter with sigma 1.5,
mode wrap, truncate 4 and float64. Field equals one at nonnegative
sites. Then draw an integer direction in [0,4) and a bit with integers(2).
Set sign 1−2 times this bit on Key, Lag and Run. All competitors may
use the probability law. Supply no seed, class, orientation, map or
practice solution as an input. Reserve g+20000 for later transfer with
changed direction codes, surface patterns and sign.

For fresh goals use default_rng(g+100000). Generate 128 independent
words in order. For each draw one integer launch in [0,576). The
first 64 use 24 independent integers in [0,4). In the other 64 draw
one such move and for each of the other 23 keep the last move when
random() < .75 and otherwise draw a fresh independent move, possibly
the same. Primary quality Q is the fraction of all 3,072 signed
readings exactly correct. Also report both regimes and whole paths.
The minimum useful gain over no growth is .04, close to one reading
per 24-step path. Harm margin .02, service target .95. Report paired
effects over the eight independent maps, simultaneous two-sided
95% Hoeffding bands with 100,000 prospective exploratory contrasts.
These uncertainty bands cannot certify small improvements on this
pilot. No confirmation or post-selection pass.

## Common deployment

Input to D01 is the launch, followed by the raw moves. Discard the
launch output. One program through 256 nodes, 32 integer state cells
and 65,536 units. A field of material features is allowed as an
internal representation, subject to the same table charges for all
solvers. Storing outputs indexed by paths or movement queries is
forbidden. Starting representation is a constant. Refit only one
sign by maximizing exact paid agreements from scratch, positive
on ties. Identical graph, memory, feature values and bindings
at 16 and 32. Later probes can test early structural predictions but
only the independent cold comparison and revision trial can act on
structural evidence after 16. The two stationary orders determine
sign for every permitted magnitude predictor.

Ten CPU seconds total for a buyer and five per fit including export,
one CPU thread and 512 MiB peak resident for each. Count cap failures
as zero. Record practice, full resource use and scoring separately.
Run a reconstruction audit and independent alternatives. Measure the
trade between buying coverage and obtaining constraints between paths.
Use a blind sampler, conventional geometric surveys, targeted
investigation, fixed library, conditional reconstruction, multiple
candidate generation methods and an independent solver exploiting
the known spatial prior. Strong fresh restarts at 32 stay eligible.
Assess a privileged field, an all-sites diagnostic and matched
information with a known rule separately. A conventional ceiling on
either structural class at either mandatory budget ends the superiority
study. Do not treat the cardinality of a set of alternatives as a
bound on the average attainable score.

If there is headroom, test a conditional spatial model learned on
paid path comparisons and use it to generate executable relationships
between positions. Test the effect of the learned prior, the choice
of temporal update, freezing, revision, deployment and transfer
separately. Withhold these reference compositions and the evaluation
surface distribution from practice. Do not expose hidden labels or
train on any of these eight groups. Keep the public law available
to competitors. No more than two substantive revisions on this
screen. The historical gates stand.
