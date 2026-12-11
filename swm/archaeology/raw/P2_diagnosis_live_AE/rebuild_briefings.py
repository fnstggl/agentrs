"""Rebuild, LLM-free, the exact briefing each executor received (frozen snapshot code + the cloned knowledge repos at the
recorded repo_head), verify it against the recorded sha256, and write per-episode briefing texts to out/briefings/."""
import glob, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ACC = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "p2_dev", "acceptance"))
from swm2.knowledge import Repository
RUNS = {"A": ("A/ab_live/system", "A_kn"), "E_on": ("E/ab_live/system_on", "E_on_kn"), "E_off": ("E/ab_live/system_off", "E_off_kn")}
os.makedirs(os.path.join(HERE, "out", "briefings"), exist_ok=True)
summary = {}
for run, (sub, kn) in RUNS.items():
    repo = Repository.open(os.path.join(HERE, "out", kn))
    ok = 0
    n = 0
    for p in sorted(glob.glob(os.path.join(ACC, sub, "episodes", "*.json"))):
        ep = json.load(open(p))
        pk = ep["knowledge"]["package"]
        view = repo.view_at(pk["repo_head"])
        t = ep["t"]
        pkg = view.package(task=str(ep["instruction"])[:2000], scope="ab/sales", budget_tokens=1500, now_t=int(t) or None)
        same = hashlib.sha256(pkg.text.encode()).hexdigest() == pk["sha256"]
        ok += same
        n += 1
        open(os.path.join(HERE, "out", "briefings", f"{run}__{ep['episode']}.txt"), "w").write(pkg.text)
        summary[f"{run}__{ep['episode']}"] = {"sha_match": same, "tokens": pkg.tokens, "catalog_ids": pkg.catalog_ids,
                                              "question_ids": pkg.question_ids, "briefing_scopes": pkg.briefing_scopes,
                                              "brief_section_tokens": len(pkg.sections.get("brief", "")) // 4,
                                              "n_active_entries": len(view.ids(statuses=("hypothesis", "confirmed", "contradicted")))}
    print(run, f"briefings rebuilt {n}, sha256 identical to the recorded package: {ok}")
json.dump(summary, open(os.path.join(HERE, "briefing_rebuild.json"), "w"), indent=1)
