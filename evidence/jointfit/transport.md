# Discover memory by following earlier inputs

Mechanism preflight on Python 3.12 collections.deque (append, pop,
clear, observe last) and Matplotlib 3.10.8 cbook._Stack (push, back,
forward, observe current). Empty operations safely do nothing.
Three anonymous commands, each carrying a positive payload. Only the
current reading or zero for empty is visible. Reset each word. The
solver gets no source identifier. No access to other entries or cursor.
We are deliberately testing a simpler interface than general software.

If an old payload disappears then returns, some path must preserve it.
With distinct tags, each interval between sightings is a path from the
observed cell to itself, with intermediate nonvisible cells. Infer sharing
of edges and cells by requiring each action to be a partial one-to-one
map on surviving tokens. A word that executes backwards to a unique
stored item constrains every earlier action on that item's path.
A discarded token need not have a destination. Ambiguity remains for
tokens never seen again. Test both directions of this inference.
Use empty-source guards for boundary moves. This is an engineered
language of copy circuits, no library of stack or queue implementations
as input to the solver. It cannot represent arbitrary memory.

8 initial short words with distinct payloads per word, then at most 8
requested words of at most 24 calls. A word yields replies after each
command. Bound 32 cells, one D01 object held from 16. Reserve 16 further
nonadaptive words to refit a four-way readout (payloads are separate
from the command). No edits to the transition graph during fitting.
Check randomly repeated payloads on queries apart from training, not
only distinct tags. Exercise deep reversal, overwrite and undo.
Report whole-stream correctness and the first failure. Include
chronological and reversed cold induction, without new probes, deletion
and restoration. Account in words AND calls, not single examples.
Expose neutral and conventional hand-library references. No claim that
a live user could be asked to expose distinct tags for free.

Headroom veto: a known library with both APIs and all six action
permutations can be checked directly. If it solves the problem, do not
spend a panel or claim G2. Nor can order-independent inference beat
its own pooled reconstruction. This is a test that a latent memory
circuit can be constructed from actions and refitted in the actual VM.
No tuning on any earlier study. No independent freeze or promotion.
