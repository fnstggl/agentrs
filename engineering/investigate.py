"""Run from this directory. A development instrument, not the v3 researcher."""
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np

import science as sci
from kernels import Bench, Space, Task, dynamic, execute, lower, measure, reference


ARMS = ("new", "ridge", "geometry", "reset", "blind", "replay", "crossed", "random", "restart", "stop")
COLLECT = 8
CAP = 32


def task_for(n, seed):
    rng = np.random.default_rng(seed)
    dims = tuple(map(int, rng.choice([16, 24, 31, 48, 64, 80, 96, 128], n + 1)))
    orders = list(rng.choice(["C", "F"], n))
    orders[int(rng.integers(n))] = "S"
    return Task(dims, "".join(orders))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def propose(params, x, prior, ids, observed, arm):
    i, mu, acquisition = sci.choose(params, x, prior, ids, observed, arm)
    alt = int(np.argmin(np.where(np.isfinite(acquisition), prior, np.inf)))
    forecast = dict(prior_ns=float(np.exp(prior[i])), conditional_ns=float(np.exp(mu[i])),
                    alternative_id=alt, alternative_conditional_ns=float(np.exp(mu[alt])))
    if arm == "stop" and acquisition[i] >= min(observed):
        return None, forecast
    return i, forecast


def act(policy, params, x, prior, hist, rng, arm):
    """Remove observations before dispatch. IDs stay public to prevent duplicates."""
    ids = [h["id"] for h in hist]
    if arm == "replay":
        return ids[len(ids) % COLLECT], None
    if arm == "random":
        return int(rng.choice(np.setdiff1d(np.arange(len(x)), ids))), None
    t = np.log([h["ns"] for h in hist])
    if arm in ("geometry", "blind"):
        t = prior[ids].copy()
    if arm == "blind":
        return int(np.argmin(np.where(np.isin(np.arange(len(x)), ids), np.inf, prior))), None
    if arm == "crossed":
        t = t[::-1].copy()
    if arm == "reset":
        # Keep the slate of unavailable IDs but delete the first 8 numerical readings.
        mask = np.ones(len(x), dtype=bool)
        mask[ids[:COLLECT]] = False
        orig = np.flatnonzero(mask)
        local = np.searchsorted(orig, ids[COLLECT:]).tolist()
        idx, forecast = policy(params, x[mask], prior[mask], local, t[COLLECT:].copy(), "new")
        forecast["alternative_id"] = int(orig[forecast["alternative_id"]])
        return int(orig[idx]), forecast
    return policy(params, x, prior, ids, t, arm if arm in ("ridge", "geometry", "stop") else "new")


def purchase(host, i, forecast):
    begin = clock()
    ns = host.buy(i)
    return dict(id=i, predicted=forecast, ns=ns, measurement_wall_ns=clock() - begin)


def pick(hist):
    buckets = {}
    for item in hist:
        buckets.setdefault(item["id"], []).append(item["ns"])
    return min(buckets, key=lambda i: np.median(buckets[i]))


def research(task, seed, model, policy=propose):
    """Collect a shared eight-trial state. Continue from immutable copies."""
    t0 = clock()
    fixed = dynamic(task)
    for tree in fixed:
        lower(tree, len(task.layout))
    dp_setup_ns = clock() - t0
    start = clock()
    sp = Space(task)
    host = Bench(sp, seed)
    # Common engineered estimate. No time from the target domain trains the model.
    prior = np.log(5000 + np.expm1(sp.x[:, 1])/60 + np.expm1(sp.x[:, 2])/12
                   + np.expm1(sp.x[:, 3])/3)
    x = sci.standardize(sp.x[:, 1:])
    x.flags.writeable = prior.flags.writeable = False
    setup_ns = clock() - start
    rng = np.random.default_rng(seed)
    begin = clock()
    ids = [sp.dp, sp.packed_dp]
    for i in np.argsort(prior):
        if int(i) not in ids:
            ids.append(int(i))
        if len(ids) == 4:
            break
    ids.extend(map(int, rng.choice(np.setdiff1d(np.arange(len(x)), ids), 4, replace=False)))
    prefix = [purchase(host, i, dict(prior_ns=float(np.exp(prior[i])))) for i in ids]
    prefix_ns = clock() - begin
    records = {}
    for arm in ARMS:
        fresh = arm in ("random", "restart")
        records[arm] = dict(events=[] if fresh else list(prefix), wall_ns=setup_ns + (0 if fresh else prefix_ns))
    # Interleave logical arms. Shared measurements are charged to every consumer.
    for _ in range(CAP):
        for arm in rng.permutation(ARMS).tolist():
            r = records[arm]
            hist = r["events"]
            if len(hist) == CAP or "stopped" in r:
                continue
            begin = clock()
            i, forecast = act(policy, model, x, prior, hist, rng, arm)
            if i is None:
                r["stopped"] = forecast
            else:
                hist.append(purchase(host, i, forecast))
            r["wall_ns"] += clock() - begin
    records["eight"] = dict(events=prefix, wall_ns=setup_ns + prefix_ns)
    exports = {"dp": sp.trees[sp.dp], "packed_dp": sp.trees[sp.packed_dp], "prior": sp.trees[int(prior.argmin())]}
    for arm, r in records.items():
        begin = clock()
        h = r["events"]
        r["chosen"] = pick(h)
        exports[arm] = sp.trees[r["chosen"]]
        r["distinct"] = len(set(e["id"] for e in h))
        r["wall_ns"] += clock() - begin
    return dict(dims=task.dims, layout=task.layout, seed=seed, prefix_digest=digest(prefix),
                records=records, exports=exports, setup_ns=setup_ns, dp_setup_ns=dp_setup_ns, prefix_ns=prefix_ns)


def judge(payload, seed, rounds=7):
    """Rebuild each exported artifact. Only the judge sees fresh input values.
    Identical artifacts share a single measurement in each randomized block.
    """
    task = Task(tuple(payload["dims"]), payload["layout"])
    plans = {k: lower(tree, len(task.layout)) for k, tree in payload["exports"].items()}
    tags = list(dict.fromkeys(plans.values()))
    rng = np.random.default_rng(seed)
    times = {k: [] for k in [*plans, "multi_dot"]}
    for _ in range(rounds):
        inputs = task.inputs(rng.integers(2**60))
        expected = reference(inputs)
        block = {}
        for ix in rng.permutation(len(tags) + 1):
            if ix == len(tags):
                val = measure(lambda: np.ascontiguousarray(np.linalg.multi_dot(inputs)), expected)
                times["multi_dot"].append(val)
            else:
                code = tags[ix]
                block[code] = measure(lambda: execute(code, inputs), expected)
        for arm, code in plans.items():
            times[arm].append(block[code])
    return times


def evaluate(rows):
    """No trimming. Ratios below one favor the adaptive policy."""
    def median(row, k):
        return np.median(row["judged_ns"][k])

    target = np.array([median(r, "new") for r in rows])
    out = {}
    for name in rows[0]["judged_ns"]:
        other = np.array([median(r, name) for r in rows])
        out[name] = dict(new_over_arm=round(float(np.exp(np.mean(np.log(target / other)))), 5),
                         new_wins=int((target < other).sum()), ties=int((target == other).sum()))
    return out


def run(seed, practice, count):
    start = clock()
    params, labels = sci.train(seed, practice)
    for v in params:
        v.flags.writeable = False
    model = dict(weights=[v.tolist() for v in params], practice=practice, science_labels=labels, wall_ns=clock()-start)
    rows = []
    for j in range(count):
        s = seed + 20000 + j
        row = research(task_for(5 + j % 2, s), s, params)
        audit(row)
        rows.append(row)
    # Lock all decisions before judging. Separate process has no search history.
    locked = [{k: r[k] for k in ("dims", "layout", "exports")} for r in rows]
    lock = digest(locked)
    before = clock()
    results = subprocess.run([sys.executable, __file__, "--judge"], check=True,
                             input=json.dumps([seed, locked]), text=True, capture_output=True)
    for r, timing in zip(rows, json.loads(results.stdout), strict=True):
        r["judged_ns"] = timing
    judge_wall_ns = clock() - before
    for r in rows:
        advantage = np.median(r["judged_ns"]["dp"]) - np.median(r["judged_ns"]["new"])
        extra = model["wall_ns"]/count + r["records"]["new"]["wall_ns"] - r["dp_setup_ns"]
        r["estimated_calls_to_repay_vs_dp"] = int(np.ceil(max(0, extra) / advantage)) if advantage > 0 else None
    return dict(protocol="agentrs-engineering-dev/1", seed=seed, numpy=np.__version__,
                model=model, cases=rows, decision_digest=lock, ratios=evaluate(rows),
                judge_wall_ns=judge_wall_ns, run_wall_ns=clock() - start)


def audit(row):
    sp = Space(Task(tuple(row["dims"]), row["layout"]))
    records = row["records"]
    if set(row["exports"]) != {*ARMS, "eight", "prior", "dp", "packed_dp"}:
        raise ValueError("export coverage")
    if any(digest(row["exports"][k]) != digest(t)
           for k, t in zip(("dp", "packed_dp"), dynamic(sp.task))):
        raise ValueError("wrong control")
    if set(records) != {*ARMS, "eight"}:
        raise ValueError("arm coverage")
    for arm, r in records.items():
        h = r["events"]
        if arm not in ("restart", "random") and digest(h[:COLLECT]) != row["prefix_digest"]:
            raise ValueError("fork mismatch")
        if arm == "stop":
            if not COLLECT <= len(h) <= CAP or (len(h) < CAP and "stopped" not in r):
                raise ValueError("stop")
        elif len(h) != (COLLECT if arm == "eight" else CAP):
            raise ValueError("budget")
        ids = [v["id"] for v in h]
        if arm == "replay":
            if ids != ids[:COLLECT] * (CAP // COLLECT):
                raise ValueError("replay")
        elif len(set(ids)) != len(ids):
            raise ValueError("duplicate")
        if any(type(i) is not int or not 0 <= i < len(sp.code) for i in ids):
            raise ValueError("invalid trial")
        if not all(np.isfinite(e["ns"]) and e["ns"] > 0 for e in h):
            raise ValueError("invalid measurement")
        if pick(h) != r["chosen"] or digest(sp.trees[r["chosen"]]) != digest(row["exports"][arm]):
            raise ValueError("wrong export")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--practice", type=int, default=512)
    parser.add_argument("--tasks", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--judge", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.judge:
        seed, locked = json.load(sys.stdin)
        print(json.dumps([judge(p, seed + 1000000 + j) for j, p in enumerate(locked)]))
    else:
        if not (1 <= args.practice <= 1000 and 1 <= args.tasks <= 1000):
            parser.error("use 1 to 1000 practice and development tasks")
        report = run(args.seed, args.practice, args.tasks)
        if args.output:
            with args.output.open("x") as out:
                json.dump(report, out, allow_nan=False)
        print(json.dumps({k: v for k, v in report.items() if k not in ("model", "cases")}, indent=2))
