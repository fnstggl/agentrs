# Audit the regression target before learning an update

The initial ridge calculation treated 5 times the signed
response as a proxy for the signed load level, with penalty
10 for an ordinary coordinate. A binary outcome has expectation
twice the positive probability minus one. At .5+f/20 this is
f/10. The proxy was half the correct scale. Its estimate is
a valid discounted competitor but cannot be called a calibrated
level regression. Preserve all measurements. The discrete climb
uses actual Bernoulli likelihood after that initialization.
Library, random and the evaluator have no such regression.

Change only the target to 10 times the response (Level). Also
use the neutral noise variance 100 divided by prior variance
2.5 as penalty 40 (Prior). In each case give the anchor 5/8
of the usual penalty, reflecting variance 4. Include a discrete
refinement from Prior (Refined). Same orientations, tapes,
rounding and all deployment rules. The intervention compares
the structural laws using their maximized signed evidence.
Use the corrected probability map throughout practice.
