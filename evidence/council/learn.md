# Learn the effect of a comparison before generating full ballots

Development intervention. The [conventional pilot](rival_plan.md)
left substantial error in both forms. On adaptive purchases projection
reached Q .93902 and .87976 at 16 and .94695 and .91028 on fresh
reconstruction at 32. The same solver on random orders reached .93107
and .85504 at 16. Exact recognition of each ranking is not possible.
Different triples can compute the same relation, and even different
relations can fit identical paid events. Test whether experience
allows a learned generator to select better unseen comparisons.
Do not infer this from training accuracy.

## Experience

For each of eight independent training histories h=0..7 use 1,000
unrelated episodes, followed by 64 validation episodes, i=0..1063.
Use Python Random seeds 5100000+10000h+i for the world, +200000
for orders and +400000 for displayed noise. One uniformly drawn
sample(range(1,13),12) priority list and a fair appeal bit followed
by the two levels and sign as in [plan](plan.md). Only roles 0..12
exist in practice. No multi-ranking arbiter, latent ranks or policy
label enters practice. Both compositions with majority voting are
held out. The inference language includes the possibility of voting
and the two temporal routes by design. Researchers supply the probes,
syntax, and final decoder. The network learns how to propose relative
order and whether to include the extra reference.

Pay for the two mandatory openers. For each of 14 exploratory words,
choose randrange(5). At 0 use sample(range(1,13),3) repeated three
times. At 1 use a size-nine sample of the same population. At 2 use
nine iid randrange(13) draws. At 3 or 4 draw nine iid choices from
a size-six sample without replacement of the nonidle roles. Then
buy 14 further traces, each starting with an ordered sample of two
different active roles followed by seven independent randint(1,12)
draws. Use the first admission in each to test predicted duels.
Finally, for (i,j)=(1,2) and (2,1) buy [i,0,j,0,i,0,j,0,i].
After correcting orientation by the two openers, use the last three
nonzero decisions on each final word for the temporal route. No
privileged target. All 32 words count, including unused outcomes.

## Shared procedure

Use only each observation prefix to estimate who challenged whom.
An apparent acceptance updates the tentative incumbent. Record directed
win and loss counts against the provisional incumbent and against
the previous proposal, distinguishing when those opponents coincide.
Allow the neural procedure to downweight misleading histories. A
shared edge encoder and recurrent node updates exchange information
between opponents for three rounds. Forecast both directions jointly
by antisymmetric logits. Read the appeal probability from pooled node
states. No item-number or case embedding. The idle marker is public.

Optimize the mean cross entropy on 14 later comparisons plus .20
times the mean on six later policy tests. Use the public mean error
as a symmetric floor in both channels. Adam .004, gradient norm clip
2, batch 32, 12 epochs. Each even zero-based epoch chooses a random
prefix length among 4,8,12,16 per example. Other epochs use all 16.
Same schedule, initialization and update count for a control shuffling
each installation's full outcome block, including probe identities,
onto another history. Independent reinitialization at 0, 100 and
1,000 practice episodes with common seed 824000+h. Fix permutations
and lengths by torch.Generator seed 841000+h, control shuffle by
851000+h. Use 16 hidden values. Evaluate all frozen models on actual
later paid responses on the 64 validation devices per history.
Check the differentiated objective by a directional finite difference.
No validation-based checkpoint selection. 10,000 remains untested.

First compare intact, untrained, neutral and scrambled proposal
procedures holding structural compilation, inference and the ordered
evidence fixed. Separate proposal and ranking changes, compare the
strongest cold and frozen controls on each history and test the
registered cuts on the actual programs. Further development depends
on whether an effective ballot enters, survives or loses at selection.
No superiority claim on the pilot.
