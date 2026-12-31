# Which frame does a camera command use?

D09 development. In the [display study](../afterglow/decision.md)
a learner reduced squared error in practice but failed to
select the most useful program from a small set. A paired
guesser can lose to conventional inference by moving a
correct decision on an almost uninformative tie. Test
direct selection training on strong alternatives that
disagree about the consequences of a proposed test. Keep
cost, candidate generation and evidence fixed in the
selection comparison.

A simulated camera on a mount accepts a sequence of
relative rotation macros. Commands referenced to the room
and to the camera can look identical in isolation. Their
products can be different in a longer sequence. A change
of reference after a previous operation is still harder
to see. Predict a component of the camera's orientation
along a fresh path. No images, moving equipment or people.

## Contract

An orientation U is a three by three signed permutation
matrix of determinant +1. Column j is camera axis j in
room coordinates. Initially U is the identity and a
reference latch t is zero. Key 0 holds the frame and
latch. Keys 1..12 perform repeatable motions. One command
has a key k and independently chosen sensor row i and
column j, each 0..2. Its public integer is 9k+3i+j in
0..116. Read entry U[i,j] after updating orientation.
Each order resets, submits eight commands and requests
eight scalar readings as a batch. No within-order
feedback. Charge one reset, eight key positions, eight
sensor positions and one read request, 18 moves and
eight real responses. All words are legal, repetitions
included. Start every experiment with [0,1,2,3,4,5,6,8]
and then [9,1,2,3,4,5,6,8]. Only one non-hold command
occurs before the third order. The two required changes
have identical paid responses on both openings.

Enumerate permutations of (0,1,2) lexicographically. For
each, draw no randomness and take sign triples from
product((1,-1),repeat=3) in order. Column j has sign
s[j] in row permutation[j]. Keep just the determinant-one
matrices. Indices run from zero, identity first. Each key
k>0 has rotation index p[k-1] in 0..23. Indices can repeat.
Where applicable use a binary frame flag f[k-1] and binary
switch flag c[k-1].

* Still resets U to the catalog entry of a nonzero key,
  with p[k-1]=k. Code uses this same mapping and reversed
  output polarity. Zero still holds.
* Bind also replaces U on a nonzero key but the catalog
  is unknown.
* Frame uses the unknown catalog and flags f. For matrix
  A of the key set U to U A if f is zero, otherwise A U.
* Clutch uses f XOR the **old** latch in place of f.
  After updating U, replace t by t XOR c for this key.
  Holding the frame never operates the switch.

The last two require noncommuting execution and the
second can need a separate delayed distinction. Keep
every generator draw, including commuting rotations,
unobservable flags and redundant switches.

## Split and endpoints

For each group g=1101400..1101407 start a fresh
numpy.random.default_rng(g). Draw p=r.integers(24,size=12)
then f and c with r.integers(2,size=12) in that order.
Draw a=r.uniform(.90,1.10)*(1-2*int(r.integers(2))) and
b=r.uniform(-.3,.3). Bind and the two changes share p,a,b.
Frame and Clutch also share f. Still and Code instead use
a=+1 and −1 respectively and b=0. Reply with a U[i,j]+b
and normal noise of standard deviation .32. Use
default_rng([944630,g]).normal(0,.32,size=(32,8))
by order and position, paired across investigations
and laws. A replay does not draw new noise.

Fresh goals use one default_rng([944631,g]) for the
two lengths 12 and 16 in order, each drawing integers(117,
size=(64,length)). Forecast the noiseless conditional mean.
Use one program and one ordinary two-parameter refit of
the reported signed entry. No clipping, zero slope at
zero variance. Quality Q averages max(0,1−abs(error)/2)
over 1,792 commands. Reversing a fully aligned unit axis
costs a full decision at nominal gain. Target .90, with
a minimum useful gain .03125 over no growth, the value
of fixing one missing unit component every 16 readings.
Also report hits within .25, length and control harms
with limit .02. Reserve g+1000 and g+2000 for transfer
and delayed tests. Eight practice histories when training.
Use the same simultaneous 50,000 allocation at .05.
Development only.

Fit on 16 and rebuild independently from 32. At both
16 and 32 refit the scalar head from zero on the identical
16-order graph. A fresh fit and a buyer each have five
single-thread CPU seconds and 512 MiB peak. Include D01
lowering and OLS in a fit. Charge a miss as zero. D01
receives one command per tick. Use generic orientation
multiplication and component projection plus the generated
motion bindings, with no answer lookup by trajectory.
Do not count supplied rotation arithmetic as learned.

## Solver interface and first contrast

buyer(ask) sends a list of eight integers and receives
a list of eight floats per order. Return a dictionary
with x,y,events including forecasts made before the
replies. solve(x,y) sees the ordered paid prefix only
and returns (spec,work), both JSON. spec is [mode,p,f,c].
Mode zero covers Still and Code, all arrays empty. Mode
one uses p only. Mode two uses p,f. Mode three uses all
three. Used lists have 12 Python integers each. No group,
hidden calibration, true mode, latent orientation, scorer
state or future goal reaches the solver.

Screen opportunity against tomography, ordinary pooled
search, active inference and an independent solver first.
Separate literal limitations from opportunities among
strong legal programs and from information available only
after 16. If there is room, compare paired decision loss
on near-tied hypotheses with value regression, shuffled
credit and conventional ranking on the same alternatives.
Give feedback only through paid simpler instances, with
full compositions held out. Retain all stronger methods,
including conventional variants. Stop using this source
for superiority at a demonstrated ordinary ceiling or
after two unsuccessful substantive revisions.
