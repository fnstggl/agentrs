"""WS-REV round-2 review: extended equivalence check of statval.rule.assemble(dproto=DISC_D3_V3) against
DiscVerifier(dproto=DISC_D3_V3).verify on real Family A v2 worlds (plumbing block 41000), beyond the committed test:
every generalisation-part test field, the v3-specific intervened_excess_ci95_lo, and which vanish statuses occur
(the pre-spec promised a vanish-INCONCLUSIVE path)."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from crucible6.discovery import disc_metric as DM, levels as LV
from crucible6.discovery.disc_verifier import DISC_D3_V3, DiscClaim, DiscVerifier, disc_protocol_sha256
from crucible6.discovery.registry import Registry
from crucible6.discovery.verifier import Arm
from crucible6.learn import RandomPolicy
from crucible6.evalx.l1a2_policies import WaitOnly
from crucible6.statval import rule as RU
print("v3 sha", disc_protocol_sha256(DISC_D3_V3))
CONFIGS = [("mixing", "controller", 1.0, 2), ("mixing", "controller", 0.5, 3), ("intake", "fused", None, 2),
           ("ignition", "fused_frozen_wait", None, 3), ("thermal", "controller_v2", 0.5, 2),
           ("thermal", "controller_v2", 1.0, 3), ("catalysis", "fused_frozen_wait", None, 5)]
for mtype, kind, p, S in CONFIGS:
    tmp = Path(tempfile.mkdtemp(dir=sys.argv[2]))
    fresh, frec = DM.family_set(f"A2-{mtype}", 8, "val", start=41000)
    novel, nrec = DM.family_set(f"A2-{mtype}", 8, "test-novel", start=41000)
    cfg = fresh.cfg
    V = DiscVerifier(cfg, fresh, frec, novel, nrec, registry=Registry(tmp / "reg"), dproto=DISC_D3_V3)
    seeds = list(range(S))
    if kind == "controller":
        cand = DM.ControllerArm("weak", "obs_only", seeds=seeds, p=p, mask_label="rev/a2/weak")
        frozen = Arm("random", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")
    elif kind == "controller_v2":
        cand = DM.ControllerArm("weak2", "obs_only_v2", seeds=seeds, p=p, mask_label="rev/a2/weak2", episodes_per_world=4)
        frozen = Arm("random", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")
    elif kind == "fused_frozen_wait":
        cand = Arm("cand", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="rev-cand-random")
        frozen = Arm("frozen", WaitOnly(cfg, 0), {s: {} for s in seeds}, tag="rev-frozen-wait")
    else:
        cand = Arm("cand", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="rev-cand-random")
        frozen = Arm("frozen", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="rev-frozen-random")
    res = V.verify(DiscClaim("rev-eq3", "rev-eq3-learner", DM.fingerprint(frec[0]), cand, frozen), full=True)
    rnd = Arm("random", V._rnd, {s: {} for s in seeds}, tag="random")
    wait = Arm("wait_only", V._wait, {0: {}}, tag="wait_only")
    t = {"cand": V.table(cand, V.fresh), "random": V.table(rnd, V.fresh), "frozen": V.table(frozen, V.fresh),
         "wait_only": V.table(wait, V.fresh), "replay": V.table(V.replay_arm(cand, V.fresh), V.fresh),
         "abl": V.table(cand, V.fresh, action_map=V.amap, pair_with=V.fresh), "ko": V.table(cand, V.ko, pair_with=V.fresh)}
    for suf, ws in (("novel", V.novel), ("nuis", V.nuis)):
        t[f"cand_{suf}"], t[f"random_{suf}"] = V.table(cand, ws), V.table(rnd, ws)
        t[f"frozen_{suf}"], t[f"wait_{suf}"] = V.table(frozen, ws), V.table(wait, ws)
    ch = res["checks"]
    stream = f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{V.fresh.provenance['set_id']}/rev-eq3"
    mine = RU.assemble(t, stream, mtype, controller=kind.startswith("controller"), dproto=DISC_D3_V3, lab=V.lab()["status"],
                       oe_status=ch["attribution"]["observation_equivalence"]["status"],
                       utility_status=ch["utility"]["status"], novelty_status=ch["novelty"]["status"])
    mc = mine["checks"]; diffs = []
    if mine["verdict"] != res["verdict"]: diffs.append("verdict")
    for c in ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility"):
        if mc[c]["status"] != ch[c]["status"]: diffs.append(f"status {c}")
    def cmp_tests(a, b, tag):
        for c, x in a.get("tests", {}).items():
            y = b["tests"][c]
            for k in ("p_one_sided", "p_holm", "ci95", "pass", "per_seed", "world_positive_fraction", "delta"):
                if x[k] != y[k]: diffs.append(f"{tag}/{c}/{k}")
    cmp_tests(mc["reproducibility"], ch["reproducibility"], "repro")
    for part in ("test_novel", "nuisance"):
        cmp_tests(mc["generalization"]["parts"][part], ch["generalization"]["parts"][part], f"gen/{part}")
    vs = {}
    for k in ("trigger_actions_to_wait", "cause_species_knockout"):
        a, b = mc["intervention"]["policy"][k], ch["intervention"]["policy"][k]
        for f in ("status", "rule", "intervened_excess_ci95_hi", "intervened_excess_ci95_lo", "drop_ci95_lo", "candidate_rate", "intervened_rate", "chance_rate"):
            if a.get(f) != b.get(f): diffs.append(f"vanish/{k}/{f}")
        vs[k] = (b.get("status"), b.get("rule"))
    print(json.dumps({"config": f"{mtype}/{kind}/p{p}/S{S}", "verdict": res["verdict"], "equal": not diffs, "diffs": diffs[:6],
                      "vanish": vs, "statuses": {c: ch[c]["status"] for c in ("reproducibility", "intervention", "generalization", "attribution")}}), flush=True)
