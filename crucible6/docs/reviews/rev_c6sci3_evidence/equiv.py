"""WS-REV: independent equivalence check of statval.rule.assemble against DiscVerifier.verify on configurations the
WS-STAT test does not cover (other types, S = 3 and 5, a frozen control that differs from random), plus a mutation
check: does the equality comparison detect plausible routing bugs in the harness? Plumbing block 41000 (8 worlds),
development data, no statistic reported."""
import sys, tempfile, json
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
from crucible6.discovery import disc_metric as DM, levels as LV
from crucible6.discovery import verifier as VF, disc_verifier as DVR
from crucible6.discovery.disc_verifier import DiscClaim, DiscVerifier
from crucible6.discovery.registry import Registry
from crucible6.discovery.verifier import Arm
from crucible6.evalx.l1a2_policies import WaitOnly
from crucible6.learn import RandomPolicy
from crucible6.statval import rule as RU

def diff_tests(a, b, where, out):
    if a.get("status") != b.get("status"):
        out.append(f"{where}: status {a.get('status')} != {b.get('status')}")
    ta, tb = a.get("tests", {}), b.get("tests", {})
    if set(ta) != set(tb):
        out.append(f"{where}: controls differ"); return
    for c in ta:
        x, y = ta[c], tb[c]
        for k in ("p_one_sided", "p_holm", "delta", "world_positive_fraction", "ci95", "pass", "per_seed"):
            if x[k] != y[k]:
                out.append(f"{where}/{c}/{k}")

def compare_all(res, mine):
    out = []
    ch, mc = res["checks"], mine["checks"]
    if mine["verdict"] != res["verdict"]:
        out.append(f"verdict {mine['verdict']} != {res['verdict']}")
    if sorted(mine["gating"]) != sorted(res["gating_checks"]):
        out.append("gating")
    for c in ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility"):
        if mc[c]["status"] != ch[c]["status"]:
            out.append(f"status {c}")
    diff_tests(mc["reproducibility"], ch["reproducibility"], "repro", out)
    for k in ("trigger_actions_to_wait", "cause_species_knockout"):
        a, b = mc["intervention"]["policy"][k], ch["intervention"]["policy"][k]
        for f in ("status", "intervened_excess_ci95_hi", "drop_ci95_lo", "candidate_rate", "intervened_rate", "chance_rate"):
            if a.get(f) != b.get(f):
                out.append(f"vanish/{k}/{f}")
    for p in ("test_novel", "nuisance"):
        diff_tests(mc["generalization"]["parts"][p], ch["generalization"]["parts"][p], f"gen/{p}", out)
    return out

CONFIGS = [("ignition", "controller", 0.6, [0, 1, 2]), ("mixing", "fused_waitfrozen", None, [0, 1, 2]),
           ("catalysis", "controller", 1.0, [0, 1, 2]), ("intake", "controller", 0.7, [0, 1, 2, 3, 4])]
summary = {}
for mtype, kind, p, seeds in CONFIGS:
    tmp = Path(tempfile.mkdtemp())
    fresh, frec = DM.family_set(f"A-{mtype}", 8, "val", start=41000)
    novel, nrec = DM.family_set(f"A-{mtype}", 8, "test-novel", start=41000)
    cfg = fresh.cfg
    V = DiscVerifier(cfg, fresh, frec, novel, nrec, registry=Registry(tmp / "reg"))
    if kind == "controller":
        cand = DM.ControllerArm("rev-weak", "obs_only", seeds=seeds, p=p, mask_label="statval-rev/equiv/weak")
        frozen = Arm("random", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")
    else:
        cand = Arm("cand", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="rev-cand-random")
        frozen = Arm("frozen", WaitOnly(cfg, 0), {s: {} for s in seeds}, tag="rev-frozen-wait")
    claim = DiscClaim("statval-rev-eq", "statval-rev-eq-learner", DM.fingerprint(frec[0]), cand, frozen)
    res = V.verify(claim, full=True)
    rnd = Arm("random", V._rnd, {s: {} for s in seeds}, tag="random")
    wait = Arm("wait_only", V._wait, {0: {}}, tag="wait_only")
    t = {"cand": V.table(cand, V.fresh), "random": V.table(rnd, V.fresh), "frozen": V.table(frozen, V.fresh),
         "wait_only": V.table(wait, V.fresh), "replay": V.table(V.replay_arm(cand, V.fresh), V.fresh),
         "abl": V.table(cand, V.fresh, action_map=V.amap, pair_with=V.fresh), "ko": V.table(cand, V.ko, pair_with=V.fresh)}
    for suf, ws in (("novel", V.novel), ("nuis", V.nuis)):
        t[f"cand_{suf}"], t[f"random_{suf}"] = V.table(cand, ws), V.table(rnd, ws)
        t[f"frozen_{suf}"], t[f"wait_{suf}"] = V.table(frozen, ws), V.table(wait, ws)
    stream = f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{V.fresh.provenance['set_id']}/statval-rev-eq"
    ch = res["checks"]
    ctrl = kind == "controller"
    kw = dict(lab=V.lab()["status"], oe_status=ch["attribution"]["observation_equivalence"]["status"],
              utility_status=ch["utility"]["status"], novelty_status=ch["novelty"]["status"])
    base = compare_all(res, RU.assemble(t, stream, mtype, controller=ctrl, **kw))
    row = {"verdict": res["verdict"], "statuses": {c: ch[c]["status"] for c in ("reproducibility", "intervention", "generalization", "attribution", "utility")},
           "equal": not base, "diffs": base[:5], "frozen_equals_random_table": bool(np.array_equal(t["frozen"], t["random"]))}
    # mutants (harness side only)
    orig_cmp, orig_van = VF.compare, DVR.vanish_test
    def run(mut):
        tt = dict(t); c2 = ctrl
        VF.compare, DVR.vanish_test = orig_cmp, orig_van
        if mut == "drop_seed_pairing":
            VF.compare = lambda *a, **k: orig_cmp(*a, **dict(k, paired=()))
        elif mut == "wrong_stream":
            VF.compare = lambda c, ctl, m, s, **k: orig_cmp(c, ctl, m, s + "/x", **k)
        elif mut == "ties_exclude":
            VF.compare = lambda *a, **k: orig_cmp(*a, **dict(k, ties="exclude"))
        elif mut == "nuisance_uses_fresh_random":
            tt["random_nuis"] = tt["random"]
        elif mut == "vanish_chance_first_seed":
            DVR.vanish_test = lambda a, b, c, *r, **k: orig_van(a, b, np.asarray(c)[:1], *r, **k)
        elif mut == "frozen_replaced_by_random":
            tt["frozen"], tt["frozen_novel"], tt["frozen_nuis"] = tt["random"], tt["random_novel"], tt["random_nuis"]
        elif mut == "controller_flag_flipped":
            c2 = not ctrl
        elif mut == "replay_replaced_by_wait":
            tt["replay"] = np.repeat(tt["wait_only"], len(seeds), 0)
        try:
            return bool(compare_all(res, RU.assemble(tt, stream, mtype, controller=c2, **kw)))
        except Exception as e:
            return f"error {type(e).__name__}"
        finally:
            VF.compare, DVR.vanish_test = orig_cmp, orig_van
    muts = ["drop_seed_pairing", "wrong_stream", "ties_exclude", "nuisance_uses_fresh_random", "vanish_chance_first_seed",
            "frozen_replaced_by_random", "controller_flag_flipped", "replay_replaced_by_wait"]
    row["mutants_detected"] = {m: run(m) for m in muts}
    summary[f"{mtype}/{kind}/p{p}/S{len(seeds)}"] = row
    print(json.dumps({f"{mtype}/{kind}/p{p}/S{len(seeds)}": row}), flush=True)
