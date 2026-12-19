"""Amendment 6 (post-hoc, exploratory): v3 with a FIXED set of worked examples (the first k bank entries) instead of
retrieval. Separate driver so the confirmatory drivers stay unchanged.
    run_fixed.py --name N --state <s32bc.json> --role VAL [--rep r]"""
import argparse, hashlib, json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa
import data as D
from run_ca import OUT, make_chat, score, slim
from swm2.cl import ContinualAgent
from swm2.cl.solve import render, shape

CFG = {"base": True, "api_gate": "ground", "examples": 3, "trust": "calibrated"}

def fixed_context(state, k=3):
    parts = []
    for i, b in enumerate(state["bank"][:k]):
        x, y = b["demo"]
        prog = "\n".join(b["program"].splitlines()[:60])
        parts.append(f"Earlier puzzle {i + 1}: example input ({shape(x)}):\n{render(x)}\nexample output ({shape(y)}):\n"
                     f"{render(y)}\nverified program:\n```python\n{prog}\n```")
    return ContinualAgent.INTRO + "\n\n" + "\n\n".join(parts)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--state", required=True)
    p.add_argument("--role", default="VAL"); p.add_argument("--rep", type=int, default=0)
    a = p.parse_args()
    state = json.loads(Path(a.state).read_text())
    ctx = fixed_context(state)
    chat = make_chat(a.name)
    d = OUT / a.name; d.mkdir(parents=True, exist_ok=True)
    recs = (d / "records.jsonl").open("a"); lock = threading.Lock()
    def one(tid):
        t = D.load(tid)
        ag = ContinualAgent(chat, state=json.loads(json.dumps(state)), learn=False, cfg=CFG)
        ag.context = ctx
        rec = ag.acquire(D.key(tid), t["train"], [x for x, _ in t["test"]])
        r = slim(rec, tid, score(rec, [y for _, y in t["test"]]))
        r.update(rep=a.rep, state=a.state, fixed_examples=True)
        with lock:
            recs.write(json.dumps(r) + "\n"); recs.flush()
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(one, D.ids(a.role)))
    (d / "meta.json").write_text(json.dumps({"state": a.state, "cfg": CFG, "fixed": True, "context_sha": hashlib.sha256(ctx.encode()).hexdigest(),
                                             "code": common.code_hashes(["experiments/swm3/conceptarc/run_fixed.py"])}, indent=1))

if __name__ == "__main__":
    main()
