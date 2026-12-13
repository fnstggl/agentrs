"""Check that no held-out AB task id appears in the live A/E run records (counts only; prints only hits)."""
import json, glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
res = json.load(open(f"{ROOT}/archaeology/raw/P2_env/ab_reservation.json"))
am = json.load(open(f"{ROOT}/archaeology/raw/P2_env/ab_reservation_amendment_1.json"))
ho = set(res["AB_HO_ID"]) | (set(res["AB_HO_APPS"]) - set(am["removed_from_AB_HO_APPS"]))
dev = set(res["AB_DEV"])
acc = f"{ROOT}/results/p2_dev/acceptance"
files = []
for crit in ("A", "E"):
    base = f"{acc}/{crit}/ab_live"
    for p in glob.glob(f"{base}/**/*", recursive=True):
        if os.path.isfile(p) and p.endswith((".json", ".jsonl", ".txt", ".md")):
            files.append(p)
files += glob.glob(f"{acc}/*.md")
hits = {}
refs = {}
for p in files:
    txt = open(p, errors="replace").read()
    for t in ho:
        if t in txt:
            hits.setdefault(p, []).append(t)
for crit, sysdirs in (("A", ["system"]), ("E", ["system_on", "system_off"])):
    for sd in sysdirs:
        for ep in sorted(glob.glob(f"{acc}/{crit}/ab_live/{sd}/episodes/*.json")):
            r = json.load(open(ep))["ref"]
            refs.setdefault(f"{crit}/{sd}", []).append(r)
print("files scanned:", len(files))
print("held-out ids:", len(ho))
print("held-out hits:", json.dumps(hits, indent=1) if hits else "NONE")
for k, v in refs.items():
    print(k, "episodes", len(v), "all in AB_DEV(+amendment):", all(r in dev or r in am["removed_from_AB_HO_APPS"] for r in v))
