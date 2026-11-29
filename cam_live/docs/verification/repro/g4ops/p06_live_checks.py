"""G4-ops probe p06: read-only checks of live planning attempt 4 (and the audit callers of attempts 1-4).

usage: python3 p06_live_checks.py RUNS_LIVE_DIR STORE_COPY_DIR
  RUNS_LIVE_DIR   runs/cam_live/live (opened read-only; nothing is written there)
  STORE_COPY_DIR  a COPY of the attempt-4 run's learner/ directory (sqlite opened with mode=ro)
Prints JSON: residual weight of CAM's learned score per decision, selection rule counts, action-result statuses,
learning timescales, verified outcomes, authorizations by caller uid (attempts 1-4) and root's operations, credential
destinations, Discord observations in the experience store / later decision contexts / learning updates, and the
number of Discord-bot-token-shaped strings in learner-side records (count only, nothing printed)."""
import collections
import json
import os
import re
import sqlite3
import sys

LIVE, STORE = sys.argv[1], sys.argv[2]
A4 = os.path.join(LIVE, "discord-100-planning-20261128T223555Z")
RUNS = ["discord-100-planning-20261128T083454Z", "discord-100-planning-20261128T104208Z",
        "discord-100-planning-20261128T144554Z", "discord-100-planning-20261128T223555Z"]


def jl(p):
    with open(p, "rb") as f:
        return [json.loads(x) for x in f if x.strip()]


out = {}
decs = jl(os.path.join(A4, "decisions.jsonl"))
w = collections.Counter()
tv = []
for r in decs:
    s = (r["data"]["decision"].get("diagnostics") or {}).get("selection") or {}
    pr = s.get("prior_residual") or {}                     # rule backbone_prior: prior + w * CAM's learned score
    wd = pr.get("weight") if isinstance(pr.get("weight"), dict) else {}
    if wd:
        w[(wd.get("weight"), wd.get("beta_cam"), wd.get("beta_cam_lcb"))] += 1
    if pr.get("share_tv") is not None:
        tv.append(pr["share_tv"])
out["residual_weight_beta_cam_lcb"] = {str(k): v for k, v in w.items()}
out["share_tv_max"] = max(tv) if tv else None
out["exploration"] = dict(collections.Counter(r["data"]["decision"].get("exploration") for r in decs))
evs = jl(os.path.join(A4, "events.jsonl"))
ar = [e["data"] for e in evs if e.get("type") == "action_result"]
out["action_result_status"] = dict(collections.Counter(d.get("status") for d in ar))
lu = [json.loads(x)["data"] for x in open(os.path.join(A4, "learning_updates.jsonl")) if x.strip()]
out["learning_timescales"] = dict(collections.Counter(u.get("timescale") for u in lu))
out["learning_with_prediction_change"] = sum(1 for u in lu if u.get("prediction_change"))
bc = 0
for u in lu:
    try:
        n = json.loads(u.get("notes") or "{}") if isinstance(u.get("notes"), str) else (u.get("notes") or {})
    except ValueError:
        n = {}
    bc += bool(n.get("behaviour_changed") or u.get("behaviour_changed"))
out["learning_behaviour_changed_flag"] = bc
mu = jl(os.path.join(A4, "meta_updates.jsonl"))
out["meta_updates"] = {"n": len(mu), "applied": sum(1 for m in mu if m["data"].get("applied"))}
out["verified_outcomes"] = [{"rid": e["rid"], "value": e["data"]["outcome"]["value"],
                             "target": e["data"]["outcome"]["target"], "status": e["data"]["outcome"]["status"],
                             "signature_checked": e["data"].get("signature_checked"),
                             "secondary": {q["name"]: q["value"] for q in e["data"]["outcome"].get("secondary", [])}}
                            for e in evs if e.get("type") == "verified_outcome"]
callers = {}
for rid in RUNS:
    rows = jl(os.path.join(LIVE, rid, "audit.jsonl"))
    a = [x["data"] for x in rows if x["event"] == "authorize"]
    callers[rid] = {"by": dict(collections.Counter(d.get("by") for d in a)),
                    "root_operations": dict(collections.Counter(d.get("operation") for d in a if d.get("by") == "uid=0"))}
out["authorizations"] = callers
rows4 = jl(os.path.join(A4, "audit.jsonl"))
out["credential_destinations"] = dict(collections.Counter(f'{x["data"].get("by")} -> {x["data"].get("destination")}'
                                                          for x in rows4 if x["event"] == "secret_access").most_common())
obs = []
for d in ar:
    if d.get("operation", "").startswith("discord.") and d.get("status") in ("ok", "failed"):
        obs += d.get("observation_ids", [])
con = sqlite3.connect(f"file:{os.path.join(STORE, 'experience.sqlite')}?mode=ro", uri=True)
refs = {r[0] for r in con.execute("select ref from items")}
exps = {r[0] for r in con.execute("select exp_id from experiences")}
ctx = set()
for r in decs:
    d = r["data"]["decision"]
    ctx.update(d.get("context_obs_ids") or [])
    ctx.update((d.get("diagnostics") or {}).get("context_item_refs") or [])
used = set()
for u in lu:
    if u.get("timescale") in ("frequent", "slow_adapters"):
        used.update(u.get("exp_ids") or [])
out["discord_observations"] = {"n": len(obs), "in_store": sum(o in refs for o in obs),
                               "in_later_contexts": sum(o in ctx for o in obs),
                               "experiences": len(exps), "exp_ids_used_by_updates": len(used),
                               "of_which_in_store": len(used & exps)}
pat = re.compile(rb"[MNO][A-Za-z0-9_-]{23,27}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,40}")
n = 0
for f in ("decisions.jsonl", "events.jsonl", "predictions.jsonl", "experiments.jsonl", "learning_updates.jsonl",
          "meta_updates.jsonl", "obstacles.jsonl", "operator_report.jsonl", "journal.md", "state.json",
          "exec/events.jsonl", "audit.jsonl"):
    p = os.path.join(A4, f)
    if os.path.exists(p):
        n += len(pat.findall(open(p, "rb").read()))
for dp, _, fs in os.walk(STORE):
    for x in fs:
        n += len(pat.findall(open(os.path.join(dp, x), "rb").read()))
out["token_shaped_strings_in_learner_side_records"] = n
print(json.dumps(out, indent=1, default=str))
