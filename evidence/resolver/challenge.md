# Buying for future probability error

This conventional competitor uses the supplied laws and supports. It
learns no parameters from earlier installations. The buyer can repeat a
word and observes only the one paid bit in return. The fitter accepts
any legal, prior-consistent transcript at either cut. It reconstructs
the finite belief from scratch and returns one list of six votes.

## Reproduction

Run from the evidence root with one CPU thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RESOLVER_CHALLENGE_LIB="$(mktemp -d)/libresolver_challenge.so"
g++ -O3 -std=c++17 -fPIC -shared resolver/challenge.cpp -o "$RESOLVER_CHALLENGE_LIB"
python -m unittest resolver.test_challenge
python -m resolver.challenge_synthetic
```

## Finite inference

Condition on the display coding from the empty word. Under equal case
weights this gives prior masses proportional to 2, 1, 1, 1 for the
normalized first flag, single supported set, Choose and Revise. Use
one deterministic basis response per possible triple under each
mechanism plus the first flag. An installation is represented by
coefficients θ on these 241 responses. Three independently drawn
versions contribute one third each. Keeping all 120³ ordered triples
per mixed mechanism gives the correct prior for duplicate versions.

For each response multiply each mixed weight by the number of its
three versions predicting that bit. Multiply deterministic weights
by three for a match, zero otherwise. This removes a common factor
without changing the posterior. Preserve all weights, including zero
entries. For a symmetric joint tensor let P be its marginal over the
first two positions and v the corresponding first-position marginal.
Within this law, E[θθᵀ] equals diag(v)/3 + 2P/3. Combine these moments
with the deterministic alternatives and center to obtain the posterior
covariance Σ. All contractions use binary64 arithmetic. These are
finite posterior calculations up to roundoff. The unknown version
draw on any actual purchase is never reconstructed from an identifier.

## Future geometry and acquisitions

For deterministic votes f and g write K(f,g) = E[f(X)g(X)] under the
specified independent future word distribution. Conditional on the
formats and length, four times this expectation equals the probability
both select an offer plus the probability both select the same token.
Average the following quantities over lengths n from 12 through 18.

For support cardinalities s,t with intersection a and union u, both
select with probability 1 − (1−s/10)ⁿ − (1−t/10)ⁿ + (1−u/10)ⁿ.
Two first or two last rules select the same token if their first
selected format agrees. This has probability a(1−(1−u/10)ⁿ)/u for
positive u, and zero for u=0. In the mixed case the common first
format also cannot repeat later in the word. Its probability is

    (a/10) × sum_{j=0}^{n−1} (1−u/10)^j (9/10)^(n−1−j).

The first flag is the first-hit rule on all ten formats.

For a proposed question let d be its 241 binary responses and μ the
posterior mean of θ. The next positive bit has probability p=μᵀd.
For 0<p<1, conditional means after the two possible answers are
μ+Σd/p and μ−Σd/(1−p). Thus the expected reduction in integrated
squared error of the unrestricted posterior prediction is

    dᵀΣKΣd / (p(1−p)).

The buyer targets this one-step reduction. It does not assume the
future six votes can implement the full posterior. Numerical endpoints
within 1e−13 of a constant reply are skipped. The saved event includes
the forecast in the actual display orientation before asking.

Every word has an equivalent order of first-appearing formats and two
flag bits per format, first and last. Distinct flags cost one extra
offer. Redundant repetitions and trailing all-zero pairs can be
removed. Pad an order with unused formats in any order. For this
order every possible support selects within its first eight formats.
Aggregate the quadratic form into 16 first and last flag coordinates.
The native routine evaluates all 2,447 nonzero legal assignments on
each proposed order by extending shorter masks. It searches random
orders, mutations, transpositions and the prior order. All attempts
including repeats are charged. The search over orders is heuristic.

## Six integer votes

Use the full 2,048-rule dictionary of both mechanisms on every subset,
including empty and full supports. Let h be the vector of goal inner
products between dictionary members and the posterior prediction.
Up to a constant and factor 36 the deployment objective is

    sum_{i,j} K(r_i,r_j) − 12 sum_i h(r_i).

Start from kernel herding, the largest marginal coefficients, and six
posterior-weighted initializations. Refine by single replacements
then every pair of vote positions for up to six sweeps. Given the
other four votes the variable cost is L(a)+L(b)+2K(a,b), where L
includes that vote's diagonal, interaction with fixed votes and the
linear term. For every pair of support sizes and methods, obtain
the minimum cross term by comparing one representative to all masks.
This is exact because common format permutations preserve K. Adding
the minimum L of the partner category gives a lower bound taking the
minimum over all partner categories. Skip a vote only if its bound
already exceeds the incumbent pair cost with 1e−10 slack. Accept
improvements exceeding 1e−12. The receipt counts all pair candidates
and separates directly scored pairs from those eliminated by bounds.
A converged run has no improving one- or two-vote replacement at that
tolerance. Larger joint moves may still improve the result.

## Checks and scope

Offer the seven formats outside a specific triple, all flags one.
Under either mixed law the failure probability is exactly the
multiplicity of that triple divided by three. Repeating one of the
same positive offers to length 12 preserves this fact. Even when
each single-format response probability matches, changing which
formats travel together can change this probability. One purchase
returns only a bit. It cannot directly reveal the multiplicity.

The tests check this witness, an independent event-state calculation
of K, finite moments by grouping equal answer patterns, an explicit
two-branch update and full flag enumeration. A separate non-buyer
history checks every unpruned pair replacement and reversal of all
displayed bits. The [synthetic receipt](challenge_synthetic.json)
uses invented versions. The two mixed examples at each law retained
positive population error at both budgets. These examples use the
same analytic kernel for post hoc population scoring. They are
engineering checks and supply no independent pilot or promotion claim.
