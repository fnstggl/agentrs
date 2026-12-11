"""Offline, LLM-free replay of recorded executor actions against fresh AB *development* worlds, to recover which
end-state assertions failed (diagnosis only; nothing here reaches any learner or repository).

Run in the AutomationBench venv with PYTHONPATH=<frozen snapshot>/src:
  PYTHONPATH=$SNAP/src /home/user/swm_ext/venvs/automationbench/bin/python -I? (no: needs PYTHONPATH) replay_grader.py

* Only development tasks: ``swm2.envs.ab.ABDev.row`` refuses reserved names and ``dev_rows`` drops reserved rows by
  name before parsing (frozen snapshot code, as used by the live runs).
* For every episode: fresh ``ABEnv``; every recorded primitive transition is re-executed in order; the replayed
  observation is compared with the recorded one (digest); then ``partial_credit`` gives the per-assertion results.
* Output: out/replay/<run>__<ep>.json (per-assertion detail, gitignored) and replay_summary.json (aggregate).
"""
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ACC = os.path.join(ROOT, "results", "p2_dev", "acceptance")
OUT = os.path.join(HERE, "out", "replay")
os.makedirs(OUT, exist_ok=True)

from swm2.envs.ab import ABDev, is_dev  # noqa: E402
from swm.adapters.automationbench import ABEnv  # noqa: E402
from automationbench.rubric import partial_credit  # noqa: E402

ID_KEY = re.compile(r"(^|_)(id|uuid|ts|url|uri)$|Id$|^channel$|^thread_ts$", re.I)


def _walk(a, b, key, out):
    """Pair recorded and replayed observation structures; collect differing identifier values."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b:
                _walk(a[k], b[k], k, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b):
            _walk(x, y, key, out)
    elif isinstance(a, (str, int)) and isinstance(b, (str, int)) and not isinstance(a, bool) and a != b \
            and key and ID_KEY.search(str(key)) and len(str(a)) >= 6:
        out[str(a)] = str(b)


def _subst(args, idmap):
    if not idmap:
        return args
    s = json.dumps(args)
    for k in sorted(idmap, key=len, reverse=True):
        s = s.replace(k, idmap[k])
    return json.loads(s)


RUNS = {"A": "A/ab_live/system", "E_on": "E/ab_live/system_on", "E_off": "E/ab_live/system_off"}
dev = ABDev(refs=[])
summary = []
for run, sub in RUNS.items():
    for p in sorted(glob.glob(os.path.join(ACC, sub, "episodes", "*.json"))):
        ep = json.load(open(p))
        ref = ep["ref"]
        assert is_dev(ref), ref
        row = dev.row(ref)
        env = ABEnv(row["info"])
        n_match = 0
        mism = []
        idmap = {}
        for tr in ep["transitions"]:
            ok, obs = env.execute(tr["action"], _subst(tr["args"], idmap))
            try:
                _walk(json.loads(tr["observation"]), json.loads(str(obs)), "", idmap)
            except (json.JSONDecodeError, TypeError):
                pass
            same = hashlib.sha1(str(obs).encode()).hexdigest()[:12] == tr["obs_digest"]
            n_match += same
            if not same:
                mism.append(tr["step"])
        st = env.state()
        score = partial_credit(st)
        res = st.get("_assertion_results", [])
        rec = {"run": run, "episode": ep["episode"], "ref": ref, "recorded_score": ep["feedback"]["score"],
               "replay_score": round(score, 4), "n_transitions": len(ep["transitions"]), "obs_match": n_match,
               "obs_mismatch_steps": mism[:20], "id_substitutions": len(idmap), "assertions": res}
        json.dump(rec, open(os.path.join(OUT, f"{run}__{ep['episode']}.json"), "w"), indent=1, default=str)
        summary.append({k: rec[k] for k in ("run", "episode", "ref", "recorded_score", "replay_score",
                                            "n_transitions", "obs_match")}
                       | {"n_scored": sum(1 for a in res if not a.get("excluded")),
                          "n_failed": sum(1 for a in res if not a.get("excluded") and not a["passed"]),
                          "failed_types": sorted({a["type"] for a in res if not a.get("excluded") and not a["passed"]})})
json.dump(summary, open(os.path.join(HERE, "replay_summary.json"), "w"), indent=1)
agree = sum(1 for s in summary if abs(s["recorded_score"] - s["replay_score"]) < 1e-6)
print(f"episodes {len(summary)}; replay score == recorded score: {agree}")
print("obs digests matched:", sum(s["obs_match"] for s in summary), "/", sum(s["n_transitions"] for s in summary))
