# When can two contacts be trusted together?

D09 development only. Forced transfer of correct [voting
connections](../quorum/decision.md) sometimes helped. A few
mistakes more than erased that benefit. The question is whether
experience can tell when to install an interacting pair of
edits. Test this in the prediction of vertical clearance on
a simulated pallet. Each observation immediately reports the
height of the newly placed part. Previously covered surfaces
remain hidden. The highest supporting contact can switch after
either a change to the part below or to the part above. Exact
endpoint inversion by testing independent first-round meanings
no longer applies. Do not use any physical equipment.

## Public experiment

Start with seven empty columns numbered 0 through 6. A part
occupies three consecutive columns with left index L in 0..4.
It can be placed forward or reversed, never turned over. A
command is 10i + 2L + r with part type i in 0..11 and reversal
bit r. Each type has three bottom heights b from 0..2, with at
least one zero, and three top heights t from 3..5. A surface
can carry a contact key numbered 1 or 2, or 0 for neutral.
Each part has one key shared by its three bottom sites and
another shared by its three top sites.

Place vertically from above. At each covered column j take
its current exposed height H and top key A. The required
vertical offset at that column is H minus the corresponding
bottom height, plus one if A and the incoming bottom key are
both nonzero and unequal. Take the maximum of those three
offsets. A zero bottom site ensures this is nonnegative.
Add it to each top height to get the new exposed heights.
Replace the three keys with the top key of this part.
Everything outside the footprint stays put. Start at height
and key zero. Observe only the highest point of the new part
plus one persistent display offset. No movement or settling
later. No view of individual contacts, keys or surface cells.

Submit six commands in order before receiving their six
heights. Charge one reset, six commands and one read, 18
input fields, six output readings. Orders one and two are
[4,4,4,4,4,4] and [0,8,0,8,0,8]. Thereafter all six-command
sequences are legal, including repeated placements and
fully independent reloads. The simulator returns the entire
height trace after each order, with no mid-order feedback.
Part zero is always a neutral block with all bottoms zero
and all tops four. Its known geometry can act as a gauge.

## Worlds and split

* Keep uses just the standard block for every type. Code
  uses the same geometry with display offset one.
* Slab uses each part's maximum top height at all three
  top positions with zero bottoms and neutral keys.
* Relief has varying top and bottom profiles, neutral keys.
* Keyed combines the same profiles with nonzero contact keys.

For each g from 1074800 through 1074807 inclusive use
numpy.random.default_rng(g). Form the 19 bottom triples
containing zero in lexicographic order. In one draw take
integers(19,size=11) for parts 1..11. Then take
integers(3,6,size=(11,3)), integers(1,3,size=(11,2))
for tops and keys (bottom then top), and integers(-2,3)
as common display offset on the three changed cases.
Retain symmetric parts, equal keys and ambiguous cases.
The fresh receiver cohort uses g+1000 and late observation
cohort g+2000. Two other source families remain unused for E.

At lengths 12 then 16 use default_rng([726284,g]) in one
stream to draw integers(120,size=(64,length)) each.
Every placement is scored on these unseen, longer jobs.
Primary Q is exact height hits over 1,792 placements.
Report exact jobs and both lengths. One additional correct
clearance in 24 placements is the minimum useful gain over
no growth. Target one. Control harm limit .02. Relief and
Keyed are the required new computations. Slab is a simpler
parameter check. Only eight independent paired groups.
Keep 50,000 two-sided simultaneous comparisons at .05 for
development. No selection of favorable draws or confirmation.

## Interpretation and cost

Export one immutable D01 graph at 16, fit only a constant
display offset from −2 through 2 by most exact paid heights,
smallest on ties. At 32 refit from scratch on the same bytes.
Also rebuild from all 32. One integer token per placement.
Keep the standard 32 cells, 256 instructions and 65,536
charge limit. Each buyer and each fit including export and
head gets five CPU seconds on one thread and 512 MiB peak.
Zero credit on a miss. Preserve failed searches, costs and
replay. Public prior includes the above geometry and laws,
without actual profiles, hidden simulator state, group IDs
or scoring access. These rules are supplied. An inferred
law by itself earns no invention credit.

Conventional solver interface solve(x,y) on two lists of
16 or 32 lists of six integers. Return ([mode,rows],log),
mode 0 for standard with empty rows, 1 slab, 2 relief,
3 keyed, with eleven lists [b0,b1,b2,t0,t1,t2,in,out]
in type order starting at type one for nonliteral cases.
buyer(ask) can call ask(list_of_six_commands) for a list of
six replies. Return a dictionary x,y,events with forecasts
recorded before replies. Use JSON values throughout.

First test reachability, ambiguity, full deployment,
fixed coverage, feedback and strong conventional fitting.
Keep every rival. If room remains, learn which interacting
surface edits to keep from paired consequences on simpler
profiles, holding out combined relief and keyed behavior.
Compare to the same executor with marginal, disabled and
exchanged feedback. Use existing diagnostic panels for
delayed revision, transfer with changed bindings and service.
No training at a demonstrated ceiling. Retire after two
substantive learner revisions at most.
