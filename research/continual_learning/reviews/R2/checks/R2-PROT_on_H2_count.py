"""R2-PROT on H2: what does "0 failures in 895,063 bitwise probe re-evaluations" count? (DIRECTIVE §11 H)

Re-derives H2's total with the same selection as proposals/H2/proto/analyze.py:nines() and splits it into
(evaluations, distinct probe inputs that were ever checked (upper bound), runs, checkpoints, environments).
Read-only over proposals/H2/proto/results/*.json.
Run: PYTHONDONTWRITEBYTECODE=1 taskset -c 49 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-PROT_on_H2_count.py
"""
import glob, json, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..", "..", "proposals", "H2", "proto", "results")
def load(p):
    for f in sorted(glob.glob(os.path.join(R, p))):
        yield f, json.load(open(f))
tot = defaultdict(lambda: {"evals": 0, "distinct_ub": 0, "runs": 0, "checkpoints": 0})
def add_log(src, log):
    t = tot[src]
    ev = sum(r.get("n_checked", 0) for r in log)
    nmax = max([r.get("n_probes", 0) for r in log] + [0])
    t["evals"] += ev; t["distinct_ub"] += min(nmax, ev); t["runs"] += 1; t["checkpoints"] += len(log)
for p, d in load("drift_A_s*.json"):
    add_log("E5-A", d["result"]["PSM-bitwise"]["probe_log"])
for p, d in load("facts_psm_bitwise*.json"):
    add_log("E1", d["probe_log"])
for p, d in load("general_*_psm_bitwise_s*.json"):
    add_log("E3", d["probe_log"])
for p, d in load("growth_*_s*.json"):
    if d["args"]["policy"] != "none":
        add_log("E6", d["probe_log"])
for p, d in load("saturation_n64_*_s*.json"):
    for r in d:
        if r["mode"] == "bitwise":
            t = tot["E2"]; t["evals"] += r["n_protected"]; t["distinct_ub"] += r["n_protected"]; t["runs"] += 1; t["checkpoints"] += 1
for p, d in load("persist_s*.json"):
    for s in ("facts", "ci"):
        r = d.get(s, {}); t = tot["E4"]
        t["distinct_ub"] += r.get("n_probes", 0); t["runs"] += 1
        for key in ("process1", "process2_after_continued_learning"):
            for kk, v in r.get(key, {}).items():
                if isinstance(v, dict) and "bit_identical" in v:
                    t["evals"] += v["n"]; t["checkpoints"] += 1
E = sum(v["evals"] for v in tot.values()); P = sum(v["distinct_ub"] for v in tot.values())
out = {"per_experiment": dict(tot), "total_evaluations": E, "distinct_probe_inputs_checked_upper_bound": P,
       "evaluations_per_distinct_probe": E / P, "runs": sum(v["runs"] for v in tot.values()),
       "environments": "1 host (Xeon Gold 6330, AVX-512), numpy 2.5.4 dispatch X86_V4, float64, H2 read code at cdae4502c",
       "naive_rule_of_three_bound_on_evaluations": 1 - 0.05 ** (1 / E),
       "rule_of_three_bound_if_only_distinct_probes_counted": 1 - 0.05 ** (1 / P),
       "remark": ("Deterministic program: repeated evaluation of one probe at one state is perfectly correlated; the "
                  "count tests the implementation under one fixed OC1-OC5 configuration and carries no information "
                  "about OC violations (the only failure mode left by Theorem 1).")}
print(json.dumps(out, indent=1))
