# Predicting agreement after several rounds

D09 development only. Carry forward [the question about joint
repairs](../carousel/decision.md). In a simulation of distributed
voting, forecast the recommendations at individual sites after
additional rounds. All sites are observed together after two
rounds. The interaction pattern is arbitrary and persists over
time. Success may require changing both the incoming and the
outgoing links of a site. The previous counter concealed most
changes. Here we can ask whether the early data identify the
missing connections and whether experience with interacting edits
helps recover them in finite search.

## Observation contract

Choose an initial mask 0 through 4095 with site zero least
significant. The first two experiments must be 0 and 4095 in
order. Every experiment resets. Load the low and then high
six bits, pulse twice and read one twelve-bit mask. Pay six
moves, including reset and read. Count twelve input and twelve
output fields. No intermediate observations. Each site has
three different sources excluding itself. Pulse all sites
simultaneously, with binary majority of the three as the update.

* Keep returns the loaded mask, unchanged. Code complements it.
* Once updates on the first pulse only.
* Relay updates at every pulse.
* Lag updates at every pulse with the first source one round
  older than the other two. Initially the older and present
  values coincide. After a pulse the present becomes the older.

For g from 1061200 through 1061207 use r = numpy.random.default_rng(g).
For each i in order 0..11 draw r.choice([j for j in range(12)
if j != i],3,replace=False).tolist(). Finally draw int(r.integers(2))
to decide whether to complement all output bits. Share both
wiring and display among the three changed cases. Retain all
draws and controls. Reserve g+1000 for transfer and g+2000 for
late evidence. No old weights. Keep two unrelated sources for E.

All parties have this update prior, command interface, input
and display conventions, budget and physical principles.
Only the evaluator knows the draw and the goals. The public
software may pass ordered masks, replies and costs, and its
own induced structures. No implicit unit index, installation
identifier, hidden activations or family. Rival interface
solve(x,y) returns ([mode,rows],log) on two lists of 16 or 32
integers. Mode 0 holds and has empty rows. Modes 1, 2 and 3
are Once, Relay and Lag, with 12 triples each in JSON lists.
buyer(ask) may call ask(mask) 32 times, returning a dictionary
with x, y, events. Include forecasts before each reply. Model
selection among these modes alone earns no invention credit.
The structural question concerns bindings of specific inputs
across distinct sites and rounds. The laws and search grammar
are supplied.

## Frozen comparison

Use the checked D01 integer interpreter. Two load tokens 0..63
and 64..127 followed by pulse tokens 128. Keep the literal
loaded board as starting representation with one extra cell
indicating whether there was a pulse. Output the integer mask
after the last pulse. Readout sees this alone. Choose the
single global complement minimizing paid bit errors, with
ties going to no inversion. At 16 and 32 fit that one parameter
from scratch over every available experiment on the identical
16-program. Compare genuine fresh 32 fits too. Keep all rivals.
Five single-thread CPU seconds per buyer, five per fit including
export and head, peak 512 MiB. Misses earn zero. Record pilot
costs and failures. Audit reruns have separate costs.

For each g use default_rng([614251,g]). In order for three and
then five pulses, draw integers(4096,size=128) as initial masks.
Use the same goals for each case. Q is correct bits / 3072.
Report exact board and per-length measures too. Target one.
Minimum useful gain over holding the input is one more correct
site in every two jobs on average (1/24). Control harm limit .02.
Required changes are Relay and Lag, with Once as an additional
simpler binding check. Use eight paired generator groups, with
one practice history per group if training proceeds. Allocate
50,000 paired two-sided simultaneous contrasts at .05 in this
screen. No confirmation or advancement from these draws.

First try to refute solvability and headroom. Find explicit
collisions, legal separators, unreachable distinctions and a
bounded reference. Test uniform, balanced and sparse fixed
interventions, joint inverse search and feedback-guided designs.
Include an independently implemented conventional method.
If there is usable room, test a shared proposer trained from
paid consequences of interacting edits on simpler compositions.
Preserve the same acquisition and competition throughout.
Retire on demonstrated saturation or after two substantive
learner revisions. Separately diagnose transfer, late revision
and service costs.
