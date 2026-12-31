# Recovering context in a line width measurement

D09 development only. On the [previous receiver](../receiver/decision.md)
late answers could not help a single sign once its orientation was clear.
Here a frozen program can support a genuinely new calibration at 32.
Can a learner recover which neighbors affect each other from measurements
of a whole line? Width matters to preview and pagination. This simplified
local typesetter has no relation to a particular font engine.

## Host

Write a nonempty line of up to 16 glyphs. Each setting is a symbol g in
0..17 and a weight w in 0..1, packed as 2g+w. A reset clears context.
The only reply is the rounded total width. Let n be length, b total bold
settings and j the number of joined boundaries. Compute

    y = sign * floor((A n + B b − C j + 4) / 8).

Independently draw integer A from 80..112, B from 8..24 and C from 16..32
uniformly with endpoints. Count glyphs, settings, resets, replies and
prefix lengths. Fix the first two purchases at symbol zero in normal
and bold separately. The sign is obvious then. Subsequent probes are
constructed from legal symbols with free choice of length and repeats.

Every font has two copies of each ordered pair over three edge classes,
shuffled once, independently of the scale. No edge label, grouping,
target law, numeric coefficients or random state accompanies the port.
Join tests ignore bold. The first glyph never joins. Compare five cases
on each draw.

* Keep and Flip have no joins, with positive and negative sign.
* Repeat joins every boundary between identical glyphs.
* Touch joins when the previous right edge equals the current left edge.
* Fuse joins on this relation only if the previous boundary did not
  join. A glyph consumed in a ligature cannot join again.

Share an independent random sign between the last three cases. Touch
and Fuse require different repairs to the same opening. Train on a
separate alphabet distribution containing just one copy of each pair,
without the held-out 18-symbol bindings. Do not treat an alphabet
extension alone as a held-out computation. For a learned intervention
reserve the composition of two-sided matching and non-overlap, and
the repeated edge types on both sides of the equality. More specific
practice restrictions must precede training. Hold fresh fonts and
practice histories out of this screen. No confirmation on these draws.

## Representation and score

Initial graph counts n and b. A single D01 graph may add a third count,
with terminal value n + 64 b + 4096 j. All counts from zero through 48.
The head sees only those three values. At each prefix fit independent
least squares from zero on absolute widths, using the minimum norm
solution on rank loss. Choose sign from the sum, positive at zero.
Predict by rounding half up in magnitude after clipping to nonnegative
and restoring sign. Stabilize numerical half ties within 1e−9. No
intercept or learned tables. Zero evidence uses the public midpoint
coefficients. Privileged true graph refit and known coefficients are
distinct diagnostics. All graph parameters must freeze at 16 even
when the rankings are close. Rebuild separately on all 32.

Primary quality is fraction of 128 fresh lines of length 24..48
within one pixel of the host answer. Half have independent symbols,
half use runs formed by repeating the last symbol with probability
one half at each new position. Draw weights independently and uniformly.
Also show exact hits and absolute errors. Goal unit is one line, study
unit is a whole font draw, shared over the five cases and buyers. An
error greater than one pixel consumes more than a one-pixel fitting
allowance. Use a minimum useful improvement of four lines per 128
against no growth for later planning. Censor unmet 90% quality at 32.
No live goal or host parameters enter inference.

## Feasibility first

Use eight paired draws for screening, keys 61200 through 61207.
Include uniform, repetition and active disagreement buyers. Fit the
base and Repeat library, random legal structures and a strong pooled
local search over both laws and all balanced assignments with calibration.
Compare fresh candidates at both budgets as well as locking the early
graph for the later refit. Report costs, cap failures and valid
independent challenges. Oversized or privileged controls only diagnose
upper frontiers. Check small exact solutions, aliasing under the full
head, structural ambiguity and short separators, no-change stopping
and a joint action. Check VM execution on novel goals. Retire for
superiority if either required case is already saturated by a realistic
nonprivileged rival. A pilot can reject, never promote. A substantial
gap below a calibrated oracle warrants a learned intervention only if
identifiability and work estimates also support it.

The public law gives strong conventional algorithms substantial prior
information. Merely choosing a supplied law or fitting a table of glyph
classes earns no invention credit. For any learned claim, require an
actual new computation generated by a learned procedure, experience
controls, matching prior for cold competition, causal and portability
tests, two independently locked panels and all G2-v2 conditions.
