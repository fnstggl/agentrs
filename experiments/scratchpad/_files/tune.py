import sys, time, json, dataclasses, itertools
sys.path.insert(0, "cam_live/src")
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from cam_live.reward.diagnose import ExperimentConfig, run_learner
def job(a):
    kind, seed, over = a
    ec = ExperimentConfig(**over)
    r = run_learner(kind, seed, ec, profile=(kind in ("learned", "mixed")))
    n = ec.n_lifetimes; q = n // 4
    return dict(kind=kind, seed=seed, over=over, first=sum(r["achieved"][:q])/q, last=sum(r["achieved"][-q:])/q, allm=sum(r["achieved"])/n,
                freq=r["action_frequency_last_quarter"], meta=r["n_meta_applied"], prof=r.get("reward_profile"), mix=r["mix"][-1], sec=r["seconds"])
if __name__ == "__main__":
    grid = json.loads(sys.argv[1]); kinds = sys.argv[2].split(","); seeds = [int(s) for s in sys.argv[3].split(",")]
    keys = list(grid); jobs = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        over = dict(zip(keys, combo))
        for k in kinds:
            for s in seeds: jobs.append((k, s, over))
    with ProcessPoolExecutor(max_workers=min(40, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(job, jobs))
    agg = {}
    for r in res:
        key = (r["kind"], json.dumps({k: v for k, v in r["over"].items() if k != "n_lifetimes"}))
        agg.setdefault(key, []).append(r)
    for (kind, over), rs in sorted(agg.items()):
        m = lambda f: round(sum(x[f] for x in rs)/len(rs), 3)
        fr = {c: round(sum(x["freq"][c] for x in rs)/len(rs), 2) for c in rs[0]["freq"]}
        line = f"{kind:12s} {over} first={m('first')} last={m('last')} all={m('allm')} meta={m('meta')} mix={m('mix')} sec={m('sec')}\n     freq={fr}"
        if rs[0]["prof"]:
            line += "\n     prof=" + str({c: round(sum(x["prof"][c]["relative"] for x in rs)/len(rs), 2) for c in rs[0]["prof"]})
        print(line, flush=True)
