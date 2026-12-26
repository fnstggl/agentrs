"""Level D (learning NEW concepts faster): an agent learns online through the OTHER half's EXP tasks, one concept
group at a time (4 tasks per group, groups in a seeded order), sequentially (each task scored before learning from it).
Experienced start (a stream state of one half) vs fresh start (empty); same sequence. The measure is the cost and
accuracy on the k-th task of each new group (k = 1..4): learning a concept faster = a steeper within-group decline.

    run_d.py --name N --state empty|<state.json> --half GB
"""
import argparse, json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa
import data as D
from run_ca import OUT, make_chat, score, slim
from swm2.cl import ContinualAgent

CFG = {"base": True, "api_gate": "ground", "examples": 3, "trust": "calibrated"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--state", required=True); p.add_argument("--half", required=True)
    a = p.parse_args()
    grps = sorted({m["group"] for m in D.SPLIT["tasks"].values() if m["half"] == a.half})
    random.Random(f"{D.SEED}:levelD:{a.half}").shuffle(grps)
    order = [(g, k, t) for g in grps for k, t in enumerate(sorted(t for t in D.ids("EXP", a.half) if D.SPLIT["tasks"][t]["group"] == g))]
    state = None if a.state == "empty" else json.loads(Path(a.state).read_text())
    ag = ContinualAgent(make_chat(a.name), state=state, learn=True, cfg=CFG)
    d = OUT / a.name; d.mkdir(parents=True, exist_ok=True)
    recs = (d / "records.jsonl").open("a")
    for g, k, tid in order:
        t = D.load(tid)
        pairs, tests, truths = t["train"], [x for x, _ in t["test"]], [y for _, y in t["test"]]
        rec = ag.acquire(D.key(tid), pairs, tests)
        r = slim(rec, tid, score(rec, truths))
        lr = ag.learn(rec, pairs, tests)
        r.update(k_in_group=k, learn_calls=lr.get("calls", 0), learn_usd=lr.get("usd", 0.0), state=a.state)
        recs.write(json.dumps(r) + "\n"); recs.flush()
        print(json.dumps({x: r[x] for x in ("tid", "k_in_group", "path", "calls", "solved")}), flush=True)
    (d / "meta.json").write_text(json.dumps({"state": a.state, "half": a.half, "cfg": CFG, "order": [t for _, _, t in order],
                                             "code": common.code_hashes(["src/swm2/cl/agent.py", "experiments/swm3/conceptarc/run_d.py"])}, indent=1))

if __name__ == "__main__":
    main()
