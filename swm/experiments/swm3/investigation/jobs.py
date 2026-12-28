"""All long jobs by name. A name says everything: what is trained, on what, with which seed."""
from swm2.investigation import classic as K
from swm2.investigation import meta as M

import buy as BU
import inventor as IV
import measure as ME
import recursion as RE
import remembering as RB
import researcher as RS
import school as SC
import scouting as SK
import building as BD
import crossing as CR
import depth as DP
import growing as GR
import tryouts as TY
import priors as PI
import choosing as CH
import climbing as CL
import heirs as HE
import families as FA
import moving as MV
import shapes as SH
import doubting as DB
import procedures as PR
import published as PU
import forming as FO
import selfset as SS
import sequences as SQ
import twins as TW
from swm2.investigation import pilots as P

SMALL = dict(d=192, blocks=4, slots=32, K=4)
BUY_ROUNDS = 200
J = {}
# stage 1: learning rate (old table pipeline, before R000004/F11; developmental only)
for lr in (3e-4, 1e-3, 2e-3, 4e-3):
    J[f"lr.gated.{lr:g}"] = (M.train, dict(name=f"lr.gated.{lr:g}", steps=1000, lr=lr, core="gated", depth=2, depths=[1, 2, 4], **SMALL))
# stage 2: main arms, same problems for the same seed
MAIN = dict(steps=3000, lr=3e-4, depth=2, depths=[1, 2, 4], **SMALL)
for core in ("gated", "hrm", "flat", "untied"):
    for seed in (0, 1, 2):
        J[f"main.{core}.{seed}"] = (M.train, dict(name=f"main.{core}.{seed}", core=core, seed=seed, **MAIN))
for seed in (0, 1, 2):
    J[f"main.blind.{seed}"] = (M.train, dict(name=f"main.blind.{seed}", core="gated", blind=True, seed=seed, **MAIN))
J["main.flatlong.0"] = (M.train, dict(name="main.flatlong.0", core="flat", seed=0, **dict(MAIN, steps=12000)))         # is the investigator limited by training? (ledger V37)
for seed in (3, 4):                                                                          # PREREG_SPEC.md: 1 to 4
    J[f"main.flat.{seed}"] = (M.train, dict(name=f"main.flat.{seed}", core="flat", seed=seed, **MAIN))
for seed in (1, 2):
    J[f"main.blindflat.{seed}"] = (M.train, dict(name=f"main.blindflat.{seed}", core="flat", blind=True, seed=seed, **MAIN))
J["main.wrong.0"] = (M.train, dict(name="main.wrong.0", core="gated", wrong=True, **MAIN))
J["main.gated_low.0"] = (M.train, dict(name="main.gated_low.0", core="gated", **dict(MAIN, lr=1.2e-4)))
# conventional learners
for n in (8, 16, 32, 64, 128):
    for origin in ("tables", "mech"):
        J[f"tune.{origin}.{n}"] = (K.tune, dict(n=n, origin=origin))
        J[f"crowd.{origin}.{n}"] = (K.crowd, dict(n=n, origin=origin))
        for kind in (("tables",) if origin == "tables" else ("mech", "newmech")):
            J[f"cmp.crowd.{kind}.{n}"] = (K.compare_crowd, dict(kind=kind, n=n))
    for kind in ("known", "tables", "mech", "newmech"):
        J[f"cmp.{kind}.{n}"] = (K.compare, dict(kind=kind, n=n))
# delayed value of a decision (F6)
for arm in TW.ARMS:
    for seed in (*range(7), *range(11, 19)):                                                 # PREREG_BOUND.md: 11 to 18
        J[f"twins.{arm}.{seed}"] = (TW.run, dict(arm=arm, seed=seed))
        J[f"twins.{arm}.{seed}.long"] = (TW.run, dict(arm=arm, seed=seed, rounds=1000, tag="long"))      # V30: limited by training?
J["recursion.tune"] = (RE.tune, {})
for lr in (3e-4, 1e-3, 3e-3):
    J[f"recursion.apprentice.{lr}"] = (RE.apprenticeship, dict(lin=100, lr=lr))
J["recursion.pilot"] = (RE.run, dict(lineage=100, generations=2))                              # development, not part of the test
for lin in RE.DEVELOPMENT:
    J[f"recursion.tune.{lin}"] = (RE.tune_part, dict(lin=lin))
for key in [0] + [1000 + s for s in range(1, 9)]:
    J[f"building.conventional.{key}"] = (BD.conventional, dict(key=key))
for seed in range(7):
    J[f"building.strong.{seed and 1000 + seed}"] = (BD.strong, dict(key=seed and 1000 + seed))
    J[f"building.store.{seed}"] = (BD.store, dict(seed=seed))
    for arm in ("all", "wrong", "summary", "rows"):
        J[f"building.second.{arm}.{seed}"] = (BD.second, dict(arm=arm, seed=seed, key=seed and 1000 + seed))
for seed in range(1, 7):
    for arm in ("all", "wrong", "summary"):
        J[f"building.{arm}.{seed}"] = (BD.judge, dict(arm=arm, seed=seed, key=1000 + seed))
for arm in ("all", "summary", "rows", "wrong"):
    J[f"building.{arm}.0"] = (BD.judge, dict(arm=arm))
    J[f"building.{arm}.long.0"] = (BD.judge, dict(arm=arm, steps=3000, tag="_long"))
for seed in list(range(4)) + list(range(1001, 1013)):
    J[f"remembering.{seed}"] = (RB.run, dict(seed=seed))
J["scouting.ordinary.0"] = (SK.conventional, {})
for seed in range(0, 9):                                                                      # a growing memory made searchable by practising on itself
    J[f"scouting.alone.{seed}"] = (SK.alone, dict(seed=seed))
for seed in [*range(4), *range(1001, 1013)]:
    J[f"climbing.{seed}"], J[f"climbing.matched.{seed}"] = (CL.run, dict(seed=seed)), (CL.matched, dict(seed=seed))
for seed, other in [(0, 1), (1, 0), (2, 3), (3, 2), *[(q, q + 1 if q not in (1008, 1012) else 1001) for q in range(1001, 1013)]]:
    J[f"doubting.{seed}"] = (DB.run, dict(seed=seed, other=other))
for seed in [*range(4), *range(1001, 1013)]:
    J[f"procedures.{seed}"] = (PR.run, dict(seed=seed))
for seed in range(6):
    J[f"choosing.headroom.{seed}"] = (CH.headroom, dict(seed=seed))
for seed in range(3):                                                                        # ICPE by its authors' code on the delayed-value problems, published network size
    for lr in (1e-4, 3e-4):
        J[f"published.icpe.{lr}.{seed}"] = (PU.run, dict(seed=seed, lr=lr, d=256, minutes=20, tag=f"_{lr}"))
for a in ("tables", "invented", "physics", "others", "mixed", "shuffled"):
    J[f"crossing.adequacy.{a}.0"] = (CR.adequacy, dict(arm=a, seed=0))
for seed in range(7):
    J[f"crossing.run.{seed}"] = (CR.run, dict(seed=seed))
    J[f"forming.run.{seed}"], J[f"forming.flat.{seed}"] = (FO.run, dict(seed=seed)), (FO.run, dict(seed=seed, flat=True, rivals=False))
    J[f"forming.adequacy.{seed}"] = (FO.adequacy, dict(seed=seed))
    J["selfset.onestep.0"], J["selfset.averaging.0"] = (SS.onestep, {}), (SS.averaging, {})
    J[f"crossing.transplants.{seed}"] = (CR.transplants, dict(seed=seed))
    J[f"crossing.careful.{seed}"] = (CR.careful, dict(seed=seed))
for seed in (*range(4), *range(1001, 1007)):                                                 # PREREG_FORMS.md: 1001 to 1006
    J[f"forming.pool.{seed}"], J[f"forming.poolflat.{seed}"] = (FO.pool, dict(seed=seed)), (FO.pool, dict(seed=seed, flat=True))
    J[f"forming.replay.{seed}"], J[f"forming.replayflat.{seed}"] = (FO.replay, dict(seed=seed)), (FO.replay, dict(seed=seed, flat=True))
for seed in (*range(4), *range(2001, 2025)):                                                 # PREREG_EDITS.md: 2001 to 2024
    J[f"procedures.outcomes.{seed}"] = (PR.outcomes, dict(seed=seed))
    J[f"procedures.recount.outcomes.{seed}"] = (PR.recount, dict(record="outcomes", seed=seed))
for seed in range(1001, 1009):
    J[f"procedures.recount.{seed}"] = (PR.recount, dict(record="procedures", seed=seed))
for seed in (*range(1001, 1009), *range(2001, 2025)):
    J[f"procedures.switch.{seed}"] = (PR.switch, dict(seed=seed))
for core in ("gated", "hrm", "flat", "untied"):
    for lr in (3e-4, 1e-3, 3e-3):
        for seed in range(3):
            J[f"depth.{core}.{lr}.{seed}"] = (DP.run, dict(kind=core, lr=lr, seed=seed))
            J[f"depth.{core}.{lr}.{seed}.one"] = (DP.run, dict(kind=core, lr=lr, seed=seed, depth=1))
            J[f"depth.{core}.{lr}.{seed}.long"] = (DP.run, dict(kind=core, lr=lr, seed=seed, steps=16000, tag="_long"))      # limited by training?
            if core == "hrm":                                                                # why it fails: gradients through all calls, or its shape? (upstream: 2 x 3 calls, the last 2 to 5 carry gradients)
                J[f"depth.hrm.{lr}.{seed}.recipe"] = (DP.run, dict(kind=core, lr=lr, seed=seed, recipe=True, tag="_recipe"))
                J[f"depth.hrm.{lr}.{seed}.upstream"] = (DP.run, dict(kind=core, lr=lr, seed=seed, depth=2, low=3, recipe=True, tag="_upstream"))
                J[f"depth.hrm.{lr}.{seed}.upstreamlong"] = (DP.run, dict(kind=core, lr=lr, seed=seed, depth=2, low=3, recipe=True, steps=16000, tag="_upstream_long"))
                J[f"depth.hrm.{lr}.{seed}.half"] = (DP.run, dict(kind=core, lr=lr, seed=seed, depth=4, tag="_half"))      # half the passes, gradients through all
for name in PI.FAMILIES:
    for seed in (0, 1, 2, *range(1001, 1013)):
        J[f"priors.{name}.{seed}"], J[f"priors.thin.{name}.{seed}"], J[f"priors.network.{name}.{seed}"] = (PI.domain, dict(name=name, seed=seed)), (PI.thin, dict(name=name, seed=seed)), (PI.network, dict(name=name, seed=seed))
for name in [q for q in PI.FAMILIES if q != "smooth"]:
    for seed in (0, 1, 2, *range(1001, 1013)):
        J[f"growing.{name}.{seed}"] = (GR.grow, dict(name=name, seed=seed))
for seed in range(1001, 1013):                                                               # PREREG_TRIALS.md
    J[f"tryouts.youth.{seed}"], J[f"tryouts.judge.{seed}"] = (TY.youth, dict(seed=seed)), (TY.judge, dict(seed=seed))
for kind, count in (("teacher", 16), ("waves", 16), ("clusters", 16), ("logic", 16), ("table", 40), ("digits", 24), ("sequence", 24)):
    J[f"tryouts.exam.{kind}"] = (TY.stock, dict(kind=kind, seed=2000, count=count))
for part in range(8):
    J[f"scouting.stock.{part}"] = (SK.make, dict(name="b", part=part))
for kind in ("mlp", "product"):
    for lr in (1e-3, 3e-3, 1e-2):
        J[f"scouting.new.{kind}.{lr}"] = (SK.train, dict(kind=kind, lr=lr, steps=1500, tag=f"_{kind}_{lr}", parts=(0, 1)))
for arm in ("full", "wrong"):
    for seed in range(7):
        J[f"scouting.{arm}.{seed}"] = (SK.train, dict(arm=arm, seed=seed, key=0 if seed == 0 else 1000 + seed))
J["school.ceiling"] = (SC.ceiling, {})
for start in ("A", "new"):
    for span in (16, 32, 64):
        for deep in (0.25, 0.5, 1.0):
            for lin in RE.DEVELOPMENT:
                J[f"school.{start}.{span}.{deep}.{lin}"] = (SC.practice, dict(lin=lin, span=span, deep=deep, start=start))
J["inventor.opponents"] = (IV.opponents, {})
for arm in ("full", "targetonly", "nofailure", "shuffled"):
    for seed in range(5):
        J[f"inventor.{arm}.{seed}"] = (IV.run, dict(arm=arm, seed=seed))
for seed in range(5):
    J[f"inventor.screen.{seed}"] = (IV.screened, dict(seed=seed))
for seed in range(1, 5):
    J[f"inventor.random.{seed}"] = (IV.chance, dict(seed=seed))
J["sequences.tune"] = (SQ.tune, {})
for seed in range(5):
    J[f"sequences.opponents.{seed}"] = (SQ.opponents, dict(seed=seed))
    for arm in ("full", "targetonly", "nofailure", "shuffled"):
        J[f"sequences.{arm}.{seed}"] = (SQ.run, dict(arm=arm, seed=seed))
for arm in RS.HOW2:
    for seed in range(20):
        J[f"researcher2.{arm}.{seed}"] = (RS.run2, dict(arm=arm, seed=seed))
J["researcher.headroom"] = (RS.headroom, {})
J["researcher.opponents"] = (RS.opponents, {})
for seed in range(7):
    J[f"researcher.judged.{seed}"] = (RS.judged, dict(seed=seed))
for arm in RS.HOW:
    for seed in range(7):
        J[f"researcher.{arm}.{seed}"] = (RS.run, dict(arm=arm, seed=seed))
for lin in range(12):
    J[f"recursion.{lin}"] = (RE.run, dict(lineage=lin))
# matched evaluation of trained investigators
for seed in (*range(1001, 1013), *range(1101, 1113)):                                         # PREREG_HEIRS.md: 1101 to 1112; 1001 to 1012 are development
    J[f"heirs.youth.{seed}"], J[f"heirs.run.{seed}"] = (TY.youth, dict(seed=seed)), (HE.run, dict(seed=seed))
for seed in (0, 1, 2):                                                                       # third level of learning, development
    J[f"families.life.{seed}"], J[f"families.false.{seed}"] = (FA.life, dict(seed=seed)), (FA.life, dict(seed=seed, false=True))
    for kind in ("waves", "rings", "plaids", "stripes"):
        J[f"families.thin.{kind}.{seed}"] = (FA.again, dict(kind=kind, seed=seed, amount=8))
        J[f"families.run.{kind}.{seed}"], J[f"families.again.{kind}.{seed}"] = (FA.run, dict(kind=kind, seed=seed)), (FA.again, dict(kind=kind, seed=seed))
for seed in range(1001, 1009):                                                              # PREREG_FAMILIES.md
    J[f"families.life.{seed}"], J[f"families.false.{seed}"] = (FA.life, dict(seed=seed)), (FA.life, dict(seed=seed, false=True))
    for kind in ("waves", "rings", "plaids", "stripes"):
        J[f"families.run.{kind}.{seed}"] = (FA.run, dict(kind=kind, seed=seed, seen=(0, 1, 2, 4, 8, 16, 64), registered=True))
for seed in range(3):                                                                        # the learner's own parts (moves.py), development
    J[f"moving.life.{seed}"], J[f"moving.lifebent.{seed}"] = (MV.life, dict(seed=seed)), (MV.life, dict(seed=seed, world="bent"))
    for world, kinds in (("flat", ("waves", "rings", "plaids", "stripes")), ("turned", ("spirals", "petals", "arms")), ("bent", ("bentwaves", "bentrings", "bentplaids", "bentstripes"))):
        for kind in kinds:
            J[f"moving.run.{kind}.{seed}"] = (MV.run, dict(kind=kind, seed=seed, world=world))
            J[f"moving.again.{kind}.{seed}"] = (MV.again, dict(kind=kind, seed=seed, world=world))
J["shapes.check"] = (SH.check, {})
J["spec.common"] = (ME.common, {})
for salt in (1001, 1002, 1003):                                                             # PREREG_SPEC.md: fresh problems
    for nm in [*[f"main.flat.{q}" for q in (1, 2, 3, 4)], "main.blindflat.1", "main.blindflat.2"]:
        J[f"spec.{nm}.{salt}"] = (ME.specialists, dict(name=nm, sizes=(8, 32), salt=salt, kinds=("tables", "mech", "newmech")))
    for kind in ("tables", "mech", "newmech"):
        for n in (8, 32):
            J[f"cmp.{kind}.{n}.{salt}"], J[f"cmp.crowd.{kind}.{n}.{salt}"] = (K.compare, dict(kind=kind, n=n, salt=salt)), (K.compare_crowd, dict(kind=kind, n=n, salt=salt))
for nm in [k for k in J if k.startswith("main.")]:
    J[f"spec.{nm}"] = (ME.specialists, dict(name=nm))
    J[f"think.{nm}"] = (ME.thinking, dict(name=nm))
# the same credit rule on real learning: measured outcome trees, then policies on them
for src in ("main.gated.0",):
    for salt in range(3):
        J[f"trees.{src}.train.{salt}"] = (P.make, dict(name=src, part="train", count=400, salt=salt))
    for part in ("known", "tables", "mech", "newmech"):
        J[f"trees.{src}.{part}"] = (P.make, dict(name=src, part=part, count=192))
        J[f"trees.{src}.{part}.fresh"] = (P.make, dict(name=src, part=part, count=192, salt=1))      # for confirmation
for arm in BU.ARMS:
    for seed in range(3):
        J[f"buy.{arm}.{seed}"] = (BU.run, dict(arm=arm, seed=seed))
for arm in ("full", "myopic", "shuffled"):                                                  # PREREG_BUY.md; the number of rounds is entered there before the first of them starts
    for seed in range(1, 7):
        J[f"buy.confirm.{arm}.{seed}"], J[f"buy.replay.{arm}.{seed}"] = (BU.run, dict(arm=arm, seed=seed, rounds=BUY_ROUNDS, tag="_confirm", salt=1)), (BU.replay, dict(arm=arm, seed=seed))
for arm in ("relative", "bound", "both", "full"):                                            # after the registered runs: what kept the learner behind the best fixed plan? (development exams)
    for seed in (0, 7, 8):
        J[f"buy.{arm}.{seed}"] = (BU.run, dict(arm=arm, seed=seed))
J["buy.long.0"] = (BU.run, dict(arm="full", seed=0, rounds=600, tag="_long"))


def find(name):
    return J[name]
