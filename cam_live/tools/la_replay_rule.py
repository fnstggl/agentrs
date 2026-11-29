"""Offline replay of rule calibrated_residual (current code) over a finished workshop run's recorded decisions:
at every recorded decision the rule's distribution is recomputed from the recorded candidates / predictions / prior,
its outcomes are fed in decision order from the run's registry; reports the expected quality of the replayed policy
vs the backbone prior on the same decisions (hidden mechanics, rate-limit aware)."""
import json, sys, glob, os, math
from types import SimpleNamespace
from cam_live.contracts import CandidateEvaluation
from cam_live.predict import trust as T
from cam_live.eval.workshop import mechanics, expected_units
run, wseed, cooldown = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
over = dict(kv.split("=", 1) for kv in sys.argv[4:])          # TrustConfig overrides, e.g. interactions=true
res = {}
for line in open(os.path.join(run, "agent/learner/prediction_registry.jsonl")):
    r = json.loads(line); d = r.get("data") or {}
    if r.get("op") == "resolve": res[d["prediction_id"]] = d
class Reg:
    def get(self, pid):
        d = res.get(pid)
        if d is None: return SimpleNamespace(resolved_at=None)
        return SimpleNamespace(resolved_at=d["resolved_at"], resolved_value=d["resolved_value"], resolved_status=d["resolved_status"], nll=d["nll"])
mech = mechanics(wseed); oracle = max(expected_units(m) for m in mech.values())
cfg = T.TrustConfig()
for k, v in over.items():
    setattr(cfg, k, type(getattr(cfg, k))(json.loads(v)))
la = T.EarnedTrust(cfg)
pol, pri, kls, prx = [], [], [], []
last = {}
for od in sorted(glob.glob(os.path.join(run, "obj*"))):
    last.clear()
    for line in open(os.path.join(od, "decisions.jsonl")):
        row = json.loads(line); d = (row.get("data") or {}).get("decision")
        if not d: continue
        evs = [CandidateEvaluation.from_dict(c) for c in d["candidates"]]
        prior = [float(e.extras.get("prior_logp", 0.0)) for e in evs]
        feas = [bool(e.feasible) for e in evs]
        p, info = la.decide(evs, prior, feas)
        eps = 0.02; nf = sum(feas)
        pf = [(1 - eps) * a + (eps / nf if f else 0) for a, f in zip(p, feas)]
        now = float(d["ts"])
        def q(e):
            a = e.action
            if a.operation != "workshop.run": return 0.0
            st = a.arguments.get("station")
            if cooldown > 0 and st in last and now - last[st] < cooldown: return 0.0
            m = mech.get((st, a.arguments.get("recipe")))
            return 0.0 if m is None else expected_units(m) / oracle
        qs = [q(e) for e in evs]
        pol.append(sum(a * b for a, b in zip(pf, qs))); pri.append(sum(a * b for a, b in zip(info["pi0"], qs)))
        px = (T.sharpen_classes(info["pi0"], [T._class_key(e.action) for e in evs], cfg.follow_temperature,
                                within=cfg.sharpen_level == "class") if cfg.sharpen_level != "candidate"
              else T.sharpen(info["pi0"], cfg.follow_temperature))   # the prior as executed (no tilt), floored
        prx.append(sum((1 - eps) * a * b + (eps / nf if f else 0) * b for a, b, f in zip(px, qs, feas)))
        kls.append(info["kl"])
        i = d["chosen_index"]
        la.note(d["decision_id"], i, pf, evs, info)        # the recorded choice (the replay does not re-draw)
        ch = evs[i].action
        if ch.operation == "workshop.run": last[ch.arguments.get("station")] = now
        la.refresh(Reg())
n = len(pol)
print("decisions", n, "replayed policy quality %.3f  prior %.3f  (diff %+.3f)  mean KL %.3f" % (sum(pol)/n, sum(pri)/n, (sum(pol)-sum(pri))/n, sum(kls)/n))
h = n // 2
print("prior as executed (follow_temperature %g, floored, no tilt) %.3f" % (cfg.follow_temperature, sum(prx) / n))
print("second half: policy %.3f prior %.3f" % (sum(pol[h:])/(n-h), sum(pri[h:])/(n-h)))
s = la.summary()
print("relevance", {k: (round(v["r"], 2), v["status"]) for k, v in s["value"]["relevance"].items()})
print("Q families (last decision)", sorted(info["coef"]))
print("W learned", [round(x, 2) for x in (s["learned_vs_prior"]["wealth_better"], s["learned_vs_prior"]["wealth_worse"])])
