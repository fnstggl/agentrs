# Saturating template method

The [prospective construction](atlas_plan.md) extends the earlier contraction solver with a second buyer and inference path. Build and test from the evidence directory after building the contraction solver.

```sh
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared reserve/atlas.cpp -o work/.cache/reserve_atlas.so
python -B -m unittest reserve.test_atlas
```

The translation unit includes `rival.cpp`. The optional `RESERVE_ATLAS` variable selects another local shared library. Both Python entry points have the same signature as in [the earlier control](rival.md).

## A structural measurement

If both ends of an edge are already saturated, even one copy is refused. With one new endpoint the first copy fills that spare. With two new endpoints two copies form a saturated pair. In every case the enlarged union is saturated. A discovery strip preserves that invariant by offering each next class twice. Once known, a one-vertex step can omit its second copy. A zero step can be omitted entirely.

Define a template by retaining one or two copies at each positive step, in discovery order. The template's width is its count of newly covered vertices, at most ten. Both copies of a fresh first request q are accepted. At each following template block of size b the previously known vertices are saturated and the only possible additional covered vertices belong to q. A singleton block has one endpoint among the previous vertices. The block introduces b minus the number of q endpoints in that block. Its entire group is saturated afterward. This inductive argument covers even a test label present in the template. The loss in each block's admission count gives the number of endpoints there. An isolated last vertex can be handled by exclusion. Paired blocks initially leave their endpoint orientation ambiguous.

## Bounded implementation

1. Offer seven doubled labels in the first discretionary session. Only Fill can admit the second copy. For the other families resume the original contraction algorithm on this new history. If the first seven pairs do not match the recorded schedule the ordinary solver also applies.
2. Build a template for up to six discovery sessions, stopping at nine vertices or if no unused endpoint is plausible. Prefer likely singleton extensions by the fractions of allowed pairs. The first four sessions stop adding blocks at an extra two-vertex step and use the rest of that strip as constraints. Later sessions can introduce additional paired groups. Orient the first extension of a two-vertex root by fixing its old endpoint. This harmless symmetry chooses one of the equivalent descriptions.
3. Repeatedly probe a class with high entropy of remaining block signatures under uniform local possibilities. Charge all 14 requests including unused idle positions. When no further block signatures can be split, reuse the original ensemble disagreement search. Only complete words and displayed outcomes are visible.
4. For inference reconstruct group roles from the actual template. Intersect endpoint domains from observed block counts. Enforce distinct pairs, propagate singleton domains and prune discovery strips by partial union sizes and gain bounds. Verify all complete assignments directly against every bit before retaining them. At most 65,000 search nodes and 64 retained points are used for a purchase, 360,000 nodes and 176 points for a fit. Large unconditioned domains use capped randomized first-solution searches. The `atlas` bill flags node and pool limits, direct replay frames and exhaustion of the represented search. Its `enumerated` field records exhaustion in this labeling, without asserting representation uniqueness, predictive identifiability or uniform prior mass. If a bounded search yields no answer, retain the rank fallback and its work. Earlier outputs and alternate policies remain separate.
5. Return a minimum-deficit member selected by the same predictive disagreement calculation on 192 synthetic words. The first retained member also appears in the work log. The forecast bank is heuristic and can undersample alternatives. It never uses a hidden policy indicator.

The tests call a separate rematcher for all 45 test pairs, verify paid response consistency on three synthetic adaptive histories and exercise all four assignment setups on a different schedule. These are development checks of the supplied conventional code. They offer no independent approval of its claims.
