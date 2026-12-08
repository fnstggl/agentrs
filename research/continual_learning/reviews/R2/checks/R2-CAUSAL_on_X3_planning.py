"""R2-CAUSAL check on X3 (VFML): what information produces the zero-shot planning score (0.93 / 0.98 at checkpoint 100
on unseen mechanism combination x unseen objective), and does it survive removing that information?

X3 protocol (run_main.py, E2): before each planning episode the learner receives an identification window of 30
transitions generated IN THE TARGET CONTEXT by an exploratory OU policy from a random start, with a clean boundary
(all 30 from the target context, and the learner is told to identify now).  Versions are identified once from that
window (MechLibrary.identify) and frozen for the 25-step CEM-MPC episode.  Here the same library, CEM settings, tasks
and common random numbers are used, and only the identification information is changed:

  window30      : X3's protocol (reproduces the reported number)
  window5       : first 5 transitions of the same window (window10 was dropped after a first, aborted run to stay
                  within the 15-CPU-min budget; its partial output is kept as *_aborted_partial.out)
  passive30     : 30 transitions in the target context with the actions held at 0 (no control excitation; F9)
  stale         : no identification: the versions active at the end of the training stream (world changed silently)
  online_start  : no free window; the agent knows an episode (new world) starts, starts from the stale versions and
                  re-identifies before every step from the transitions of its OWN episode so far (planner's actions)
  online_slide  : as online_start but the boundary is NOT known: identification uses the last 30 transitions, which at
                  episode start are 30 OU transitions from the previous (last-stream) context (evaluation-time
                  identify() has no change point, so this protocol is pessimistic for X3)
  online_observe: the boundary is NOT known and X3's OWN online inference is used: a deep copy of the library is
                  fed 30 previous-context transitions and then every episode transition through MechLibrary.observe
                  (gate, change-point test, spawn/switch, commits); the planner uses the copy's active versions
                  (added after the seed-0 run; seed 0 gets it from R2-CAUSAL_on_X3_planning_online.py)
  oracle_ids    : per variable the library version whose majority TRUE mechanism equals the target's (upper bound)

Also measured: identification accuracy per protocol, and parent-set recovery of the library (MAP parent set of each
version vs the true parents of its majority mechanism).  The seed-0 v2 library is LOADED from X3's saved results
(proposals/X3/proto/results/fml_s0_v2.npz, read-only); for other seeds the FML (v2) learner is retrained on the identical
stream with X3's run_main data protocol and kept in memory only.
Usage: ... python R2-CAUSAL_on_X3_planning.py <seed> [n_tasks]   -> R2-CAUSAL_on_X3_planning_s<seed>.json
"""
import sys
sys.dont_write_bytecode = True
import json, os, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
X3 = os.path.join(ROOT, "proposals", "X3", "proto")
sys.path.insert(0, X3)
from fml import MechLibrary                                           # noqa: E402
from mechworld import MechWorld, OUExplorer, make_stream, rollout     # noqa: E402
from baselines import cem_mpc_episode, random_episode                 # noqa: E402
from run_main import CtxData, unseen_combos, make_task, reward_fn     # noqa: E402

torch.set_num_threads(1)
SEGLEN, NSEG = 100, 100


def train_fml(seed, stream, world):
    """Identical to run_main.py's data loop for FML (rule v2)."""
    lib = MechLibrary(cp_decide=True, name="FML")
    rng = np.random.default_rng(30_000 + seed)
    pol = OUExplorer(np.random.default_rng(40_000 + seed))
    s = rng.uniform(-1, 1, world.J)
    tid = 0
    for ctx in stream:
        truth = np.array(ctx)
        for t in range(SEGLEN):
            if tid % 40 == 0:
                s = rng.uniform(-1, 1, world.J)
            a = pol()
            s2 = world.step(s[None], a[None], ctx, rng)[0]
            lib.observe(s, a, s2, truth=truth, tid=tid)
            s = s2; tid += 1
    return lib


def version_truth(lib, stream, prov=None):
    """(gi, k) -> majority true version id of the transitions committed to it."""
    out = {}
    for gi in range(len(lib.groups)):
        for k, v in lib.versions[gi].items():
            if prov is not None:
                tids = prov.get(f"{gi}:{k}", [])
                labs = [stream[t // SEGLEN][gi] for t in tids]
                cnt = {}
                for l in labs:
                    cnt[l] = cnt.get(l, 0) + 1
            else:
                cnt = {}
                for key, c in v["counts"].items():
                    cnt[key[0]] = cnt.get(key[0], 0) + c
            out[(gi, k)] = (max(cnt, key=cnt.get) if cnt else None, sum(cnt.values()) if cnt else 0)
    return out


def id_acc(assign, vt, ctx):
    return float(np.mean([vt.get((j, assign[j]), (None, 0))[0] == ctx[j] for j in range(len(ctx))]))


def online_episode(lib, reward, s0, world, ctx, env_rng, plan_rng, vt, init_assign, prefix=None, window=None,
                   T=25, H=8, pop=128, elites=16, iters=3):
    """X3's cem_mpc_episode, verbatim, except that the model's version assignment is re-identified before every step
    from (prefix + the episode's own transitions)[-window:]."""
    s = s0.copy(); mean = np.zeros((H, 2)); R = 0.0
    hist_S, hist_A, hist_S2 = ([], [], []) if prefix is None else (list(prefix[0]), list(prefix[1]), list(prefix[2]))
    assign = list(init_assign); accs = []
    for t in range(T):
        if len(hist_S) > 0:
            sl = slice(-window, None) if window else slice(None)
            assign = lib.identify(np.array(hist_S[sl]), np.array(hist_A[sl]), np.array(hist_S2[sl]))
        accs.append(id_acc(assign, vt, ctx))
        f = lambda X, U, a_=tuple(assign): lib.predict(X, U, list(a_))
        std = np.full((H, 2), 0.7)
        for _ in range(iters):
            acts = np.clip(mean[None] + std[None] * plan_rng.standard_normal((pop, H, 2)), -1, 1)
            S = np.repeat(s[None], pop, 0); ret = np.zeros(pop)
            for h in range(H):
                S = np.clip(f(S, acts[:, h]), -3, 3)
                ret += reward(S)
            el = acts[np.argsort(-ret)[:elites]]
            mean, std = el.mean(0), el.std(0) + 0.05
        a = mean[0]
        s_new = world.step(s[None], a[None], ctx, env_rng)[0]
        hist_S.append(s.copy()); hist_A.append(a.copy()); hist_S2.append(s_new.copy())
        s = s_new
        R += float(reward(s[None])[0])
        mean = np.concatenate([mean[1:], np.zeros((1, 2))])
    return R, float(np.mean(accs)), accs[-1]


def observe_episode(lib, reward, s0, world, ctx, env_rng, plan_rng, vt, pre, T=25, H=8, pop=128, elites=16,
                    iters=3):
    """X3's cem_mpc_episode, verbatim, with the model = a deep copy of the library that keeps learning online through
    its own MechLibrary.observe (no boundary given).  The planner uses the copy's currently active versions."""
    import copy
    L = copy.deepcopy(lib)
    for a_, b_, c_ in zip(*pre):
        L.observe(a_, b_, c_)
    s = s0.copy(); mean = np.zeros((H, 2)); R = 0.0; accs = []
    for t in range(T):
        assign = list(L.active)
        accs.append(id_acc(assign, vt, ctx))
        f = lambda X, U, a_=tuple(assign): L.predict(X, U, list(a_))
        std = np.full((H, 2), 0.7)
        for _ in range(iters):
            acts = np.clip(mean[None] + std[None] * plan_rng.standard_normal((pop, H, 2)), -1, 1)
            S = np.repeat(s[None], pop, 0); ret = np.zeros(pop)
            for h in range(H):
                S = np.clip(f(S, acts[:, h]), -3, 3)
                ret += reward(S)
            el = acts[np.argsort(-ret)[:elites]]
            mean, std = el.mean(0), el.std(0) + 0.05
        a = mean[0]
        s_new = world.step(s[None], a[None], ctx, env_rng)[0]
        L.observe(s, a, s_new)
        s = s_new
        R += float(reward(s[None])[0])
        mean = np.concatenate([mean[1:], np.zeros((1, 2))])
    return R, float(np.mean(accs)), accs[-1], L.n_modules() - lib.n_modules()


def passive_window(world, ctx, seed, n=30):
    rng = np.random.default_rng(900_000 + seed * 1000 + sum((i + 1) * 7 ** i * v for i, v in enumerate(ctx)))
    S, A, S2 = [], [], []
    s = rng.uniform(-1, 1, world.J)
    for t in range(n):
        a = np.zeros(2)
        s2 = world.step(s[None], a[None], ctx, rng)[0]
        S.append(s); A.append(a); S2.append(s2); s = s2
    return np.array(S), np.array(A), np.array(S2)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    n_tasks = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    t0 = time.time()
    world = MechWorld(seed)
    stream = make_stream(seed, NSEG)
    npz = os.path.join(X3, "results", f"fml_s{seed}_v2.npz")
    if os.path.exists(npz):
        lib = MechLibrary.load(npz)
        prov = json.load(open(os.path.join(X3, "results", f"fml_s{seed}_v2_prov.json")))
        vt = version_truth(lib, stream, prov)
        src = "loaded " + os.path.relpath(npz, ROOT)
    else:
        lib = train_fml(seed, stream, world)
        vt = version_truth(lib, stream)
        src = "retrained (run_main protocol, rule v2)"
    t_train = time.time() - t0
    stale = list(lib.active)
    cdata = CtxData(world, seed)
    visited = set(stream)
    seen_versions = [set(c[j] for c in stream) for j in range(world.J)]
    # parent-set recovery of the library
    pr = []
    for gi in range(len(lib.groups)):
        for k in lib.versions[gi]:
            c = lib._post(gi, k)
            P = lib.sets[int(np.argmax(c["logw"][:, 0]))]
            tv = vt[(gi, k)][0]
            pr.append(dict(var=gi, version=k, true_version=tv, n=vt[(gi, k)][1], map_parents=list(P),
                           true_parents=list(world.true_parents(gi, tv)) if tv is not None else None,
                           correct=(tv is not None and tuple(sorted(P)) == world.true_parents(gi, tv)),
                           map_weight=float(np.exp(c["logw"][:, 0].max()))))
    # majority-mechanism -> best version (oracle ids)
    best = {}
    for (gi, k), (tv, n) in vt.items():
        if tv is not None and n > best.get((gi, tv), (None, -1))[1]:
            best[(gi, tv)] = (k, n)

    def tasks(prng, n):
        combos = unseen_combos(prng, visited, seen_versions, n)
        out = []
        for i, c in enumerate(combos):
            G, g = make_task(prng)
            out.append((c, G, g, prng.uniform(-1, 1, world.J)))
        return out

    # (a) X3's exact checkpoint-100 tasks (reproduction), (b) n_tasks fresh tasks from an independent rng
    seg = NSEG - 1
    sets = {"x3_tasks": tasks(np.random.default_rng(60_000 + seed * 1000 + seg), 6),
            "fresh_tasks": tasks(np.random.default_rng(777_000 + seed), n_tasks)}
    # previous-context prefix for online_slide: 30 OU transitions in the last stream context
    last = stream[-1]
    pre = rollout(world, last, np.random.default_rng(880_000 + seed), 30, reset_every=30)
    protos = ["oracle", "random", "window30", "window5", "passive30", "stale", "online_start",
              "online_slide", "online_observe", "oracle_ids"]
    rows = {k: [] for k in sets}
    for setname, tl in sets.items():
        for i, (c, G, g, s0) in enumerate(tl):
            rew = reward_fn(G, g)
            es = (70_000 + seed * 10_000 + seg * 10 + i) if setname == "x3_tasks" else (990_000 + seed * 1000 + i)
            (IS, IA, IS2), _ = cdata(c)
            row = dict(ctx=list(c), goal_vars=G, goal=list(map(float, g)))
            row["oracle"] = cem_mpc_episode(lambda X, U: world.mean_next(X, U, c), rew, s0, world, c,
                                            np.random.default_rng(es), np.random.default_rng(es + 1))
            row["random"] = random_episode(rew, s0, world, c, np.random.default_rng(es), np.random.default_rng(es + 2))
            fixed = {"window30": lib.identify(IS, IA, IS2), "window5": lib.identify(IS[:5], IA[:5], IS2[:5]),
                     "passive30": lib.identify(*passive_window(world, c, seed)), "stale": stale,
                     "oracle_ids": [best.get((j, c[j]), (stale[j], 0))[0] for j in range(world.J)]}
            for p, asg in fixed.items():
                row[p] = cem_mpc_episode(lambda X, U, a_=tuple(asg): lib.predict(X, U, list(a_)), rew, s0, world, c,
                                         np.random.default_rng(es), np.random.default_rng(es + 1))
                row[p + "_idacc"] = id_acc(asg, vt, c)
            R, am, al = online_episode(lib, rew, s0, world, c, np.random.default_rng(es), np.random.default_rng(es + 1),
                                       vt, stale)
            row["online_start"], row["online_start_idacc_mean"], row["online_start_idacc_last"] = R, am, al
            R, am, al = online_episode(lib, rew, s0, world, c, np.random.default_rng(es), np.random.default_rng(es + 1),
                                       vt, lib.identify(*pre), prefix=pre, window=30)
            row["online_slide"], row["online_slide_idacc_mean"], row["online_slide_idacc_last"] = R, am, al
            R, am, al, nsp = observe_episode(lib, rew, s0, world, c, np.random.default_rng(es),
                                             np.random.default_rng(es + 1), vt, pre)
            row["online_observe"], row["online_observe_idacc_mean"], row["online_observe_idacc_last"] = R, am, al
            row["online_observe_new_versions"] = nsp
            row["elapsed_s"] = time.time() - t0
            rows[setname].append(row)
            print(setname, i, {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()
                               if k in protos or k.endswith("idacc") or k.endswith("idacc_mean")}, flush=True)

    def scores(rs):
        out = {}
        for p in protos[2:]:
            num = sum(r[p] - r["random"] for r in rs); den = sum(r["oracle"] - r["random"] for r in rs)
            per = [(r[p] - r["random"]) / (r["oracle"] - r["random"]) for r in rs]
            ida = [r.get(p + "_idacc", r.get(p + "_idacc_mean")) for r in rs]
            out[p] = dict(A=round(num / den, 3), B_median=round(float(np.median(per)), 3),
                          mean_return=round(float(np.mean([r[p] for r in rs])), 2),
                          idacc=None if ida[0] is None else round(float(np.mean(ida)), 3))
        out["oracle_mean_return"] = round(float(np.mean([r["oracle"] for r in rs])), 2)
        out["random_mean_return"] = round(float(np.mean([r["random"] for r in rs])), 2)
        return out

    res = dict(seed=seed, library=src, n_versions=lib.n_modules(), modules_per_var=lib.modules_per_group(),
               train_or_load_s=t_train, stale_assignment=stale, last_stream_ctx=list(last),
               parent_set_recovery=dict(fraction_correct=float(np.mean([p["correct"] for p in pr])), versions=pr),
               scores={k: scores(v) for k, v in rows.items()},
               scores_pooled=scores(rows["x3_tasks"] + rows["fresh_tasks"]), rows=rows, wall_s=time.time() - t0)
    print(json.dumps(dict(scores=res["scores"], pooled=res["scores_pooled"],
                          parent_set_recovery=res["parent_set_recovery"]["fraction_correct"],
                          n_versions=res["n_versions"]), indent=1))
    p = os.path.join(HERE, f"R2-CAUSAL_on_X3_planning_s{seed}.json")
    json.dump(res, open(p + ".tmp", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
