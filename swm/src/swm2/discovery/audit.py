"""``python -m swm2.discovery.audit``: what has really been shown, rebuilt from raw records and checkpoints.

Two separate answers. *Execution*: were the required experiments done, adequately trained and controlled? A missing one fails, a negative one does not.
*Claims*: SUPPORTED, UNSUPPORTED, INCONCLUSIVE or NOT TESTED, by rules written down before the results existed:
  - a positive difference on development data is at most INCONCLUSIVE; SUPPORTED needs worlds that were never used for any decision (dataset names starting with ``confirm``);
  - UNSUPPORTED needs a learner that stopped improving with more training; otherwise the result is INCONCLUSIVE (training-limited);
  - intervals are cluster bootstraps over law families or seeds, never over single worlds alone.
Exit code 0 = execution complete, 1 = something required is missing or broken. ``--hook`` prints the open points to stderr and exits with 2 instead, the form a Stop hook needs.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

from . import broken
from . import detect as D
from . import records as R
from .neural_jobs import score

ST = ("SUPPORTED", "UNSUPPORTED", "INCONCLUSIVE", "NOT TESTED")
PRIMARY = ("rwm", "fast", "law")                                                             # three different ways to turn evidence into a belief, each trained from random weights
BUILT_ON = {"whole": "law", "library": "law"}                                                                   # learned revision on top of a trained ``law``; its training adequacy is that of the learner it extends
STILL = 0.03                                                                                 # doubling the steps still gains more than this = training-limited


def ok(recs):
    return {k: r["result"] for k, r in recs.items() if "result" in r}


def verdict(ci, fresh, adequate=True, margin=0.0):
    lo, hi = ci[1], ci[2]
    if lo > margin:
        return "SUPPORTED" if fresh else "INCONCLUSIVE", "" if fresh else "positive on development data only"
    if hi <= margin:
        return ("UNSUPPORTED", "") if adequate else ("INCONCLUSIVE", "training-limited")
    return "INCONCLUSIVE", "interval includes no effect"


# ---- adequacy ----------------------------------------------------------------------------------------------------------------------------------
def adequacy(T):
    """Per kind: which budgets, sizes and rates were tried, and does more training still help?"""
    out = {}
    for kind in sorted({t["kind"] for t in T.values()}):
        r = [t for t in T.values() if t["kind"] == kind and not t.get("init", True) and not t.get("families") and not t.get("plan")]      # continued runs say nothing about budgets from scratch
        if not r:                                                                             # staged learners: runs of the updater alone on the same frozen activations
            st = [t for t in T.values() if t["kind"] == kind and t.get("init") and "slow." in t["frozen"] and not t.get("families") and not t.get("also")]
            top = max({t["init"] for t in st}, key=lambda i: (sum(t["init"] == i for t in st), i), default=None)                  # ties by name: a set has no fixed order
            r = [t for t in st if t["init"] == top]
        if not r:
            continue
        rec = lambda t: (t.get("horizon", 0), t.get("rel", 0.0), str(t["cfg"].get("logs", False)), bool(t["cfg"].get("touch", False)))      # budgets are only comparable under one recipe: the one studied most
        best = max({rec(t) for t in r}, key=lambda q: (sum(rec(t) == q for t in r), q))
        r = [t for t in r if rec(t) == best]
        top = max(t["worlds"] for t in r)
        by = {}
        for t in [t for t in r if t["worlds"] == top]:
            by.setdefault(t["steps"], []).append(float(score(t["curve"]).mean()))
        s = sorted(by)
        gain = [(b, round(min(by[a]) - min(by[b]), 3)) for a, b in zip(s[:-1], s[1:])]
        worlds = {}
        for t in [t for t in r if t["steps"] >= 1000]:
            worlds.setdefault(t["worlds"], []).append(float(score(t["curve"]).mean()))
        out[kind] = {"best": round(min(min(v) for v in by.values()), 3), "steps": s, "gain_from_more_steps": gain, "worlds": {k: round(min(v), 3) for k, v in sorted(worlds.items())},
                     "D": sorted({(t["cfg"]["D"], t["cfg"]["width"]) for t in r}), "lr": sorted({t["lr"] for t in r}), "seeds": sorted({t["seed"] for t in r}),
                     "training_limited": (not gain) or gain[-1][1] > STILL,
                     "fits_training_worlds": round(min(float(score(t["train_curve"]).mean()) for t in r), 3)}
    return out


NOTHING_LOST = {"new_kind.no_forgetting": 0.05, "new_kind.unlabelled_known": 0.05, "new_kind.rehearsal_known": 0.05, "unseen_none": 0.05, "doubt.known": 0.05}                         # claims that nothing is lost: the lower end must stay above minus this margin (written before the freeze)
MORE = {"doubt.crucible": "Doubt about the own experience helps in worlds far from practice (second freeze)", "doubt.known": "Doubt about the own experience costs nothing in worlds of practised laws (second freeze)", "unseen_none": "Asking for a missing entity costs nothing where none is missing", "mechanism": "The mechanism helps against the same learner without it", "beats": "The declared learner learns worlds from the same evidence better than the strongest engineered learner",
        "experience_new_laws": "More previous worlds make worlds with laws never practised cheaper to learn", "episodes": "Whole episodes with own choice of experiments: better than the engineered learner",
        "unseen": "An entity nobody measures is found and used", "transfer": "The advantage holds elsewhere", "new_kind": "A few worlds of a law never practised make its later worlds cheaper, without forgetting"}


CONTROL = {"experience_new_laws.twin": "the same training with another seed (should show nothing)", "new_kind.wrong_member": "a member that practised another new law (should show little)",
           "new_kind.forgetting_without_library": "what is lost if the learner itself practises the new law", "transfer.ml.shuffled": "physics weights against the same weights shuffled",
           "self_improvement.told": "an improver that knows a good change (must succeed)", "self_improvement.small.told": "an improver that knows a good change (must succeed)", "self_improvement.twin": "the ancestor trained again with another seed (should show nothing)",
           "transfer.untrained": "the untrained architecture against the engineered learner"}                                              # measured to read the claims by; never a claim about the system


def against_twin(k, all_):
    """Claims about experience must also beat a second training with all worlds (added after the confirmation had shown that two such trainings can differ by 0.06; it can only take claims away)."""
    m = re.match(r"(experience|experience_new_laws)\.(few\d+)\.confirm$", k)
    q = m and {"experience": "known", "experience_new_laws": "laws"}[m[1]]
    r = ok({j: all_[j] for j in (f"F.{q}.{m[2]}", f"F.{q}.base1") if j in all_}) if m else {}
    if len(r) < 2:
        return None
    from .confirm import gained
    a, b = r[f"F.{q}.{m[2]}"], r[f"F.{q}.base1"]
    return D.boot(gained(b["curve"]) - gained(a["curve"]), by=b["family"])


# ---- claims -------------------------------------------------------------------------------------------------------------------------------------
def claims(all_):
    T, C = {k: v for k, v in ok({k: v for k, v in all_.items() if k.startswith("N.train.")}).items() if not v.get("told")}, []      # privileged diagnosis runs are never evidence
    ad = adequacy(T)
    add = lambda i, text, st, why="", **num: C.append({"id": i, "claim": text, "status": st, "why": why, **num})

    def one(i, text, v):
        ci = D.boot(v["difference"], by=v.get("cluster"))
        slack = next((x for k, x in NOTHING_LOST.items() if i.startswith(k)), 0.0)
        st, why = verdict([x + slack for x in ci], str(v.get("dataset", "")).startswith("confirm"), v.get("adequate", True))
        if v.get("flags"):
            st, why = "UNSUPPORTED", ", ".join(v["flags"])
        tw = against_twin(i, all_)
        if tw and tw[1] <= 0 and st == "SUPPORTED":
            st, why = "INCONCLUSIVE", f"not beyond a second training with all worlds: {tw[0]:.3f}; {tw[1]:.3f} to {tw[2]:.3f}"
        ctl = next((x for k, x in CONTROL.items() if i.startswith(k)), None)
        if ctl:
            C.append({"id": i, "claim": f"{ctl} [{i}]", "status": "difference" if ci[1] > 0 else "loss" if ci[2] <= 0 else "none", "why": "", "difference": ci, "control": True})
            return
        add(i, text, st, why or (f"judged as not worse by more than {slack}" if slack else ""), difference=ci)

    ev = ok({k: v for k, v in all_.items() if k.startswith("A.evidence.")})
    for kind in (*PRIMARY, *BUILT_ON):
        r = [e for e in ev.values() if e["kind"] == kind]
        if not r:
            add(f"evidence.{kind}", f"{kind}: predictions improve because of correct evidence", "NOT TESTED")
            continue
        e = sorted(r, key=lambda q: q["dataset"].startswith("confirm"))[-1]
        L = lambda c: np.log(np.asarray(c)[:, -1] + 0.01)
        c = np.asarray(e["curves"]["correct"])
        v = D.evidence(L(c), np.log(c[:, 0] + 0.01), {k: L(q) for k, q in e["curves"].items() if k != "correct"})
        ci = D.boot(np.log(c[:, 0] + 0.01) - L(c), by=e["family"])
        st, why = verdict(ci, e["dataset"].startswith("confirm"))
        if v["flags"]:
            st, why = "UNSUPPORTED", ", ".join(v["flags"])
        add(f"evidence.{kind}", f"{kind}: predictions improve because of correct evidence", st, why, gain=ci, lost={k: round(x, 2) for k, x in v.items() if k.startswith("lost")},
            state=D.state_change(e["belief_change"])["flags"])

    ref = ok({k: v for k, v in all_.items() if k.startswith("N.ref.")})
    for kind in (*PRIMARY, *BUILT_ON):
        best, trained = None, BUILT_ON.get(kind, kind)
        for t in T.values():
            if t["kind"] == kind and (best is None or (t["valid"].startswith("confirm"), -score(t["curve"]).mean()) > (best["valid"].startswith("confirm"), -score(best["curve"]).mean())):
                best = t
        base = {k: v for k, v in ref.items() if best and v["dataset"] == best["valid"]}
        text = f"{kind}: learns worlds from the same evidence better than the strongest engineered learner"
        if best is None or not base:
            add(f"beats_engineered.{kind}", text, "NOT TESTED")
            continue
        b = min(base.values(), key=lambda v: score(v["curve"]).mean())
        if list(b["family"]) != list(best["family"]) or best.get("order") != "stored":
            add(f"beats_engineered.{kind}", text, "NOT TESTED", f"run {best['tag']} lists its worlds in another order, so the learners cannot be paired")
            continue
        ci = D.boot(score(b["curve"]) - score(best["curve"]), by=best["family"])
        st, why = verdict(ci, best["valid"].startswith("confirm"), trained in ad and not ad[trained]["training_limited"])
        add(f"beats_engineered.{kind}", text, st, why, difference=ci, baseline=b["name"], run=best["tag"])

    a, b = (ok({k: v for k, v in all_.items() if k.startswith("B.shortcut." + n)}) for n in ("with_cue", "cue_randomised"))
    text = "The instrument exposes a learner that relies on an irrelevant cue, and training without the correlation cures it"
    if len(a) < 5 or len(b) < 5:
        add("diagnostic.shortcut", text, "NOT TESTED", f"{len(a)} and {len(b)} of 5 seeds")
    else:
        f = lambda q, c: [x[c]["sign_accuracy"][-1] for x in q.values()]
        x, y = (D.shortcut(f(q, "familiar"), f(q, "randomised"), f(q, "reversed")) for q in (a, b))
        add("diagnostic.shortcut", text, "SUPPORTED" if x["flags"] and not y["flags"] else "UNSUPPORTED", with_cue=x, cue_randomised=y, scrambled=float(np.mean(f(b, "scrambled_outcomes"))))

    for env, fixed in (("scan_read", 0.75), ("finder", None), ("chain", None)):
        r = ok({k: v for k, v in all_.items() if k.startswith(f"C.delayed.{env}.")})
        text = f"{env}: credit for later consequences finds experiments that have no immediate value"
        if len(r) < 3:
            add(f"delayed.{env}", text, "NOT TESTED", f"{len(r)} of 3 seeds")
            continue
        d = [v["credit_learned"]["accuracy"][-1] - max(v["credit_immediate"]["accuracy"][-1], fixed or 0) for v in r.values()]
        ci = D.boot(d)
        st, why = verdict(ci, True)
        add(f"delayed.{env}", text, st, why, learned=[round(v["credit_learned"]["accuracy"][-1], 3) for v in r.values()], immediate=[round(v["credit_immediate"]["accuracy"][-1], 3) for v in r.values()],
            random_continuation=[round(v["credit_random"]["accuracy"][-1], 3) for v in r.values()], scans_first=[round(v["credit_learned"]["first_is_scan"], 2) for v in r.values()])

    for env in ("finder", "chain"):
        r = ok({k: v for k, v in all_.items() if k.startswith(f"C.scaffold.{env}.")})
        text = f"{env}: practising the last decision first and all experiment types equally removes the failure of delayed credit"
        if len(r) < 3:
            add(f"scaffold.{env}", text, "NOT TESTED", f"{len(r)} of 3 seeds")
            continue
        e = [(v["belief_unbalanced"][q]["accuracy"][-1]) for q in ("backward_balanced", "old_recipe", "immediate") for v in r.values()]
        n = len(r)
        ci = D.boot(np.array(e[:n]) - np.maximum(e[n:2 * n], e[2 * n:]))
        st, why = verdict(ci, True)
        add(f"scaffold.{env}", text, st, why, difference=ci)

    r = ok({k: v for k, v in all_.items() if k.startswith("E.history.")})
    text = "The same surprise leads to different updates after different histories, beyond any single forgetting rate"
    if len(r) < 5:
        add("diagnostic.history", text, "NOT TESTED", f"{len(r)} of 5 seeds")
    else:
        g = {k: [v["gain"][k] for v in r.values()] for k in ("persistent", "glitch", "delayed")}
        e = [np.mean([q["best_shared_forgetting"] - q["learned"] for q in v["error"].values()]) for v in r.values()]
        c1, c2 = D.boot(np.array(g["persistent"]) - np.maximum(g["glitch"], g["delayed"]), n=4000), D.boot(e)
        st, why = verdict((0, min(c1[1] - 0.3, c2[1]), min(c1[2] - 0.3, c2[2])), True)
        add("diagnostic.history", text, st, why, gains={k: np.round(v, 2).tolist() for k, v in g.items()}, error_reduction=c2)

    for i, text in (("experience", "More previous worlds make new worlds cheaper to learn (not only better guessed at the start)"), ("transfer.families", "The advantage holds for laws never practised"),
                    ("transfer.simulators", "The advantage holds in independently written simulators"), ("transfer.ml", "Physics experience helps to learn real network training"),
                    ("representation", "A representation built by the learner improves unseen interventions and its removal undoes the gain"),
                    ("selector", "Learned experiment choice beats the best fixed choice rule with the same updater"),
                    ("self_improvement", "The system improves its own learning algorithm on fresh worlds at equal compute"), ("improver", "The improved system produces better later improvements than its ancestor")):
        r = ok({k: v for k, v in all_.items() if k.startswith(f"X.{i}.")})
        if not r:
            add(i, text, "NOT TESTED")
            continue
        final = {k: v for k, v in r.items() if str(v.get("dataset", "")).startswith("confirm")}
        for k, v in (final or dict([list(r.items())[-1]])).items():                            # every confirmation record is shown, none is picked; before the confirmation the newest development record
            one(k[2:], f"{text} [{k[len(i) + 3:]}]", v)
    seen = {c["id"] for c in C}
    for k, v in ok({k: v for k, v in all_.items() if k.startswith("X.")}).items():            # everything else that was measured after the freeze
        if k[2:] not in seen and str(v.get("dataset", "")).startswith("confirm") and "difference" in v:
            one(k[2:], f"{MORE.get(k.split('.')[1], 'Contrast')} [{k[2:]}]", v)
    return C, ad


# ---- competence ladder ----------------------------------------------------------------------------------------------------------------------------
LEVELS = {0: "fit a small consistent set of episodes", 1: "infer unknown continuous parameters", 2: "tell apart mechanisms that look alike", 3: "hidden state, delay, hysteresis, change",
          4: "choose informative experiments, also with delayed value", 5: "build a representation that was missing", 6: "learn unfamiliar mechanisms faster after experience",
          7: "carry the advantage to other simulators", 8: "carry it to real network training", 9: "improve the own learning algorithm", 10: "improve the improver"}
PARTS = ("behaviour", "positive_control", "negative_control", "fixed_baseline", "learning_from_experience", "adversarial", "diagnostics")


def ladder(all_):
    """A level counts as shown only if every part exists and the behaviour passes its own recorded threshold with both controls behaving as they must."""
    out, main = [], None
    if os.path.exists(os.path.join(R.ROOT, "FREEZE.json")):
        main = json.load(open(os.path.join(R.ROOT, "FREEZE.json")))["tags"].get("main")
    for n, text in LEVELS.items():
        r = ok({k: v for k, v in all_.items() if k.startswith(f"L.{n}.")})
        if not r:
            out.append({"level": n, "text": text, "status": "NOT TESTED", "missing": list(PARTS)})
            continue
        v = r.get(f"L.{n}.{main}", sorted(r.items())[-1][1])                                   # the learner that was declared before the confirmation, if there is one
        miss = [p for p in PARTS if p not in v]
        if miss:
            out.append({"level": n, "text": text, "status": "INCONCLUSIVE", "missing": miss})
            continue
        good = v["behaviour"]["value"] >= v["behaviour"]["needed"]
        ctrl = v["positive_control"]["value"] >= v["behaviour"]["needed"] and v["negative_control"]["value"] < v["behaviour"]["needed"]
        good, more = good and v["adversarial"]["passed"], v["behaviour"]["value"] > v["fixed_baseline"]["value"]
        st = "INCONCLUSIVE" if not ctrl or (good and not more) else ("SUPPORTED" if good else "UNSUPPORTED")
        why = "a control did not behave as it must" if not ctrl else ("passes its bar, but a fixed rule does as well" if good and not more else "")
        out.append({"level": n, "text": text, "status": st, "why": why, **{p: v[p] for p in PARTS}})
    return out


# ---- execution ---------------------------------------------------------------------------------------------------------------------------------------
REQUIRED = [("Shortcut diagnostic, two training conditions", "B.shortcut.", 10), ("Delayed-experiment diagnostic", "C.delayed.", 9), ("Staged against from-scratch training", "C.scratch.", 9), ("Cause of the failure of delayed credit", "C.scaffold.", 6),
            ("Contradictory-history diagnostic", "E.history.", 5), ("Engineered baselines on the same evidence", "N.ref.", 3), ("Evidence dependence of the primary learners", "A.evidence.", 2),
            ("Representation insufficiency (F)", "X.representation.", 1), ("Structural novelty by type (D)", "X.novelty.", 1), ("Previous experience", "X.experience.", 1),
            ("Selector against fixed choice rules", "X.selector.", 1), ("Transfer to independent simulators", "X.transfer.simulators.", 1), ("Transfer to real network training", "X.transfer.ml.", 1),
            ("Self-improvement at equal compute", "X.self_improvement.", 1), ("Improver against its ancestor", "X.improver.", 1)]


def execution(all_, ad):
    out = []
    for text, pre, n in REQUIRED:
        k = [j for j in all_ if j.startswith(pre)]
        bad = [j for j in k if "error" in all_[j]]
        out.append({"requirement": text, "have": len(k) - len(bad), "need": n, "ok": len(k) - len(bad) >= n, "crashed": bad})
    prim = [k for k in ad if k in PRIMARY]
    out.append({"requirement": "Two substantially different primary learners trained", "have": len(prim), "need": 2, "ok": len(prim) >= 2})
    for k in prim:
        a = ad[k]
        full = len(a["steps"]) >= 3 and len(a["worlds"]) >= 4 and len(a["D"]) >= 3 and len(a["lr"]) >= 2
        out.append({"requirement": f"Training adequacy studied: {k} (3 budgets, 4 world counts, 3 widths, 2 rates)", "have": [len(a["steps"]), len(a["worlds"]), len(a["D"]), len(a["lr"])], "need": [3, 4, 3, 2], "ok": full})
    b = broken.self_test()
    out.append({"requirement": "Deliberately broken learners are caught", "have": sum(v[2] for v in b.values()), "need": len(b), "ok": all(v[2] for v in b.values())})
    led = open(os.path.join(R.ROOT, "FAILURE_LEDGER.md")).read()
    heads = re.findall(r"^## (F\d+)\. (.*)$", led, re.M)
    opened = [h for h, t in heads if "(open" in t or "cause open" in t]
    out.append({"requirement": "Every failure in the ledger has a tested explanation", "have": len(heads) - len(opened), "need": len(heads), "ok": not opened, "open": opened})
    return out


def reproduce(all_, n=2):
    """Re-evaluates stored checkpoints on a few worlds and compares with the stored curves. Skipped (and said so) when the checkpoints are not on this machine."""
    from . import neural as N
    from .neural_eval import ckpt, data
    T, out, G = ok({k: v for k, v in all_.items() if k.startswith("N.train.")}), [], {}
    have = [t for t in T.values() if os.path.exists(os.path.join(R.ART, f"N_{t['tag']}.pkl")) and os.path.exists(os.path.join(R.ART, f"ep_{t['valid']}.pkl"))]
    for t in sorted(have, key=lambda t: score(t["curve"]).mean())[:n]:
        g = G.setdefault(t["valid"], data(t["valid"]))
        f, c = N.curves(N.load(ckpt(t["tag"])["model"]), g)
        out.append({"run": t["tag"], "largest_difference": float(np.abs(c - np.asarray(t["curve"])).max()), "ok": bool(np.abs(c - np.asarray(t["curve"])).max() < 2e-3)})
    return out, len(T) - len(have)


def build(check=True):
    all_ = R.load()
    c, ad = claims(all_)
    rep, gone = reproduce(all_) if check else ([], 0)
    ex = execution(all_, ad)
    ex.append({"requirement": "Saved curves can be reproduced from saved checkpoints", "have": sum(r["ok"] for r in rep), "need": max(1, len(rep)), "ok": bool(rep) and all(r["ok"] for r in rep), "not_on_this_machine": gone})
    stale = sorted(j for j, r in all_.items() if r["code"] != R.code_digest(*r["modules"]))
    return {"execution_complete": all(e["ok"] for e in ex), "execution": ex, "claims": c, "ladder": ladder(all_), "adequacy": ad, "reproduction": rep,
            "records": len(all_), "crashed": [j for j, r in all_.items() if "error" in r], "made_by_older_code": stale, "cpu_hours": round(sum(r["cpu_s"] for r in all_.values()) / 3600, 2), "dollars": 0.0}


def text(a):
    L = ["EXECUTION: " + ("complete" if a["execution_complete"] else "INCOMPLETE")]
    L += [f"  [{'ok' if e['ok'] else '--'}] {e['requirement']}: {e['have']} of {e['need']}" + (f" (open: {', '.join(e['open'])})" if e.get("open") else "") for e in a["execution"]]
    L.append("COMPETENCE LADDER")
    L += [f"  {l['level']:>2} {l['status']:<13}{l['text']}" + (f" ({l['why']})" if l.get("why") else "") for l in a["ladder"]]
    L.append("CLAIMS")
    for c in sorted(a["claims"], key=lambda c: bool(c.get("control"))):
        if c.get("control") and "CONTROLS (difference shown or not)" not in L:
            L.append("CONTROLS (difference shown or not)")
        num = c.get("difference") or c.get("gain") or c.get("error_reduction")
        L.append(f"  {c['status']:<13}{c['claim']}" + (f"  [{num[0]:.3f}; {num[1]:.3f} to {num[2]:.3f}]" if num else "") + (f" ({c['why']})" if c["why"] else ""))
    L.append("TRAINING ADEQUACY")
    L += [f"  {k}: best {v['best']}, steps {v['steps']}, gains {v['gain_from_more_steps']}, worlds {v['worlds']}, widths {v['D']}, rates {v['lr']}, seeds {v['seeds']}" + (", TRAINING-LIMITED" if v["training_limited"] else ", converged")
          for k, v in a["adequacy"].items()]
    L.append(f"RECORDS {a['records']}, crashed {len(a['crashed'])}, made by older code {len(a['made_by_older_code'])}, CPU hours {a['cpu_hours']}, dollars {a['dollars']}")
    return "\n".join(L)


if __name__ == "__main__":
    A = build(check="--fast" not in sys.argv)
    if "--json" in sys.argv:
        print(json.dumps(A, default=str, indent=1))
    else:
        print(text(A))
    if "--hook" in sys.argv and not A["execution_complete"]:
        print("Research is not finished:\n" + "\n".join("- " + e["requirement"] for e in A["execution"] if not e["ok"]), file=sys.stderr)
        sys.exit(2)
    sys.exit(0 if A["execution_complete"] else 1)
