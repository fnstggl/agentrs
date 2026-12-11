"""Seeded, stratified, hashed partition of the AutomationBench DEVELOPMENT tasks for the NEO protocol.

    # AB venv, $0: app signature of every dev task (service names only; no task text is written or printed)
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python experiments/p2/neo_ab/partition.py apps
    # any venv: build partition.json from dev_apps.json (deterministic), then check it
    python experiments/p2/neo_ab/partition.py build
    python experiments/p2/neo_ab/partition.py verify
    python experiments/p2/neo_ab/partition.py summary

Splits of ``swm2.envs.ab.dev_task_names()`` (444 = AB_DEV + the 13 amendment-1 names):
* ``exclude``: the 4 dev tasks whose ``slack_message_exists`` assertion can never pass
  (``swm2.envs.ab.AB_UNSATISFIABLE_DEV_TASKS``, archaeology/P2_diagnosis_live_AE.md §0);
* ``learn`` (100) in stream order, ``test_dev`` (100), ``practice_pool`` (the rest; Team SW's loop gets it).

Method (all deterministic from ``seed``):
1. Strata are domains (the task-name prefix). Learn and test quotas per domain by largest remainder, proportional
   to the domain's size after exclusion.
2. Inside a domain, implicit stratification by app: each task's *primary app* is the rarest app of its service set
   (ties by name); tasks are ordered by (primary app, sha256(seed:name)) and drawn by systematic sampling with a
   seeded start, so every primary-app group is spread over the splits in proportion to its size.
3. ``test_dev`` is drawn first, then ``learn`` from the rest. When ``prefer_test`` names tasks of a domain (the
   round-2 plain-baseline probe set, so its no-memory episodes can be reused), that domain's ``test_dev`` part is
   drawn from those tasks only (same systematic method, so still app-balanced). Round 2's set is ``S[52:87]`` of
   the sales dev names shuffled by ``random.Random(0)``: a seeded random subset of sales, independent of apps, so
   the restriction does not select on anything the stratification uses. The overlap and a balance comparison with
   the unrestricted partition are recorded.
4. ``learn`` is stored in stream order (``random.Random(seed)`` shuffle).

The app signature of a task is ``automationbench.runner.compute_allowed_services(initial_state, [], zapier_tools)``:
the services the task's world is seeded with plus those its granted tools belong to. Assertions (grader data) are
NOT passed, so nothing evaluator-side is read. The partition is experimenter-side metadata: no learner sees it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from neo_ab.common import DEV_APPS, PARTITION, SEED, atomic_write, domain_of, sha256_obj  # noqa: E402

METHOD = ("neo_ab.partition/1: exclude unsatisfiable; domain strata with largest-remainder quotas; inside a domain "
          "systematic sampling over (primary app = rarest app, sha256(seed:name)) with a seeded start; test_dev "
          "first (restricted to prefer_test where given), learn from the rest; learn in Random(seed) stream order")
SPLITS = ("learn", "test_dev", "practice_pool")


# ============================================================================================== pure core
def _h(seed: int, name: str) -> str:
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def quotas(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """Largest-remainder allocation of ``total`` over strata proportional to ``sizes`` (ties by name)."""
    n = sum(sizes.values())
    if n == 0 or total == 0:
        return {k: 0 for k in sizes}
    raw = {k: total * v / n for k, v in sizes.items()}
    q = {k: int(raw[k]) for k in sizes}
    rest = total - sum(q.values())
    for k in sorted(sizes, key=lambda k: (-(raw[k] - q[k]), k))[:rest]:
        q[k] += 1
    return {k: min(q[k], sizes[k]) for k in sizes}


def primary_apps(names: Iterable[str], apps: dict[str, list[str]]) -> dict[str, str]:
    names = list(names)
    freq = Counter(a for n in names for a in set(apps.get(n, [])))
    return {n: (min(set(apps.get(n, [])), key=lambda a: (freq[a], a)) if apps.get(n) else "-") for n in names}


def systematic(tasks: list[str], k: int, seed: int, primary: dict[str, str], salt: str) -> list[str]:
    """``k`` of ``tasks`` by systematic sampling over the (primary app, hash) order, seeded start."""
    if k <= 0:
        return []
    if k >= len(tasks):
        return sorted(tasks)
    order = sorted(tasks, key=lambda n: (primary.get(n, "-"), _h(seed, n)))
    u = random.Random(f"{seed}:{salt}").random()
    step = len(order) / k
    return sorted(order[int((i + u) * step)] for i in range(k))


def build(names: list[str], apps: dict[str, list[str]], *, seed: int = SEED, n_learn: int = 100,
          n_test: int = 100, exclude: Iterable[str] = (), prefer_test: Iterable[str] = (),
          domain: Callable[[str], str] = domain_of) -> dict[str, Any]:
    """The partition (splits only; ``finish`` adds summary and hash)."""
    exclude = sorted(set(exclude) & set(names))
    pool = sorted(set(names) - set(exclude))
    if n_learn + n_test > len(pool):
        raise ValueError(f"learn {n_learn} + test {n_test} > {len(pool)} tasks")
    prefer = set(prefer_test) & set(pool)
    primary = primary_apps(pool, apps)
    by_dom: dict[str, list[str]] = {}
    for n in pool:
        by_dom.setdefault(domain(n), []).append(n)
    sizes = {d: len(v) for d, v in by_dom.items()}
    tq, lq = quotas(n_test, sizes), {}
    left = {d: sizes[d] - tq[d] for d in sizes}
    lq = quotas(n_learn, left)
    learn, test = [], []
    for d in sorted(by_dom):
        tasks = by_dom[d]
        pref = sorted(t for t in tasks if t in prefer)
        src = pref if pref and len(pref) >= tq[d] else tasks
        t_d = systematic(src, tq[d], seed, primary, f"test:{d}")
        rest = [t for t in tasks if t not in set(t_d)]
        l_d = systematic(rest, lq[d], seed, primary, f"learn:{d}")
        test += t_d
        learn += l_d
    learn_order = sorted(learn)
    random.Random(seed).shuffle(learn_order)
    used = set(learn) | set(test)
    return {"seed": seed, "method": METHOD, "exclude": exclude, "learn": learn_order, "test_dev": sorted(test),
            "practice_pool": sorted(t for t in pool if t not in used), "primary_app": primary}


def tv(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()) or 1, sum(b.values()) or 1
    return round(0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b)), 4)


def balance(p: dict[str, Any], apps: dict[str, list[str]], domain: Callable[[str], str] = domain_of
            ) -> dict[str, Any]:
    """Learn vs test_dev: total-variation distance of domains and primary apps; mean absolute difference of the
    share of tasks that use each app."""
    L, T = p["learn"], p["test_dev"]
    prim = p["primary_app"]
    inc_l = Counter(a for n in L for a in set(apps.get(n, [])))
    inc_t = Counter(a for n in T for a in set(apps.get(n, [])))
    allapps = set(inc_l) | set(inc_t)
    mad = sum(abs(inc_l[a] / max(1, len(L)) - inc_t[a] / max(1, len(T))) for a in allapps) / max(1, len(allapps))
    return {"tv_domain": tv(Counter(map(domain, L)), Counter(map(domain, T))),
            "tv_primary_app": tv(Counter(prim[n] for n in L), Counter(prim[n] for n in T)),
            "app_share_mean_abs_diff": round(mad, 4)}


def summarize(p: dict[str, Any], apps: dict[str, list[str]], domain: Callable[[str], str] = domain_of
              ) -> dict[str, Any]:
    """Counts by domain and by app per split (no task text)."""
    out: dict[str, Any] = {"counts": {s: len(p[s]) for s in SPLITS}, "exclude": len(p["exclude"])}
    out["by_domain"] = {s: dict(sorted(Counter(map(domain, p[s])).items())) for s in SPLITS}
    out["by_app"] = {s: dict(sorted(Counter(a for n in p[s] for a in set(apps.get(n, []))).items(),
                                    key=lambda kv: (-kv[1], kv[0]))) for s in SPLITS}
    out["by_primary_app"] = {s: dict(sorted(Counter(p["primary_app"][n] for n in p[s]).items(),
                                            key=lambda kv: (-kv[1], kv[0]))) for s in SPLITS}
    out["balance_learn_vs_test"] = balance(p, apps, domain)
    return out


def content_hash(p: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of what defines the partition (seed, method, splits in order, exclude)."""
    return sha256_obj({k: p[k] for k in ("seed", "method", "exclude", "learn", "test_dev", "practice_pool")})


def finish(p: dict[str, Any], apps: dict[str, list[str]], *, overlap: dict[str, Any] | None = None,
           sources: dict[str, Any] | None = None, domain: Callable[[str], str] = domain_of) -> dict[str, Any]:
    out = {"format": "neo_ab.partition/1", **{k: p[k] for k in ("seed", "method", "exclude", "learn",
                                                               "test_dev", "practice_pool")}}
    out["exclude_reason"] = ("unsatisfiable slack_message_exists check (channel name compared with channel_id; "
                             "archaeology/P2_diagnosis_live_AE.md section 0; swm2.envs.ab.AB_UNSATISFIABLE_DEV_TASKS)")
    out["primary_app"] = p["primary_app"]
    out["sources"] = sources or {}
    out["round2_plain_overlap"] = overlap or {}
    out["summary"] = summarize(p, apps, domain)
    out["sha256"] = content_hash(out)
    return out


def check(p: dict[str, Any], *, all_names: Iterable[str] | None = None, is_dev: Callable[[str], bool] | None = None
          ) -> list[str]:
    """Problems with a partition (empty: fine): hash, disjointness, coverage, reserved names."""
    errs = []
    if p.get("sha256") != content_hash(p):
        errs.append("sha256 does not match the partition content")
    sets = {s: set(p[s]) for s in SPLITS}
    sets["exclude"] = set(p["exclude"])
    keys = list(sets)
    for i, a in enumerate(keys):
        if len(p[a]) != len(sets[a]):
            errs.append(f"{a} has duplicates")
        for b in keys[i + 1:]:
            if sets[a] & sets[b]:
                errs.append(f"{a} and {b} overlap ({len(sets[a] & sets[b])})")
    every = set().union(*sets.values())
    if all_names is not None and every != set(all_names):
        errs.append(f"splits cover {len(every)} names, the dev set has {len(set(all_names))}")
    if is_dev is not None:
        bad = [n for n in every if not is_dev(n)]
        if bad:
            errs.append(f"{len(bad)} names are not development tasks")
    return errs


# ============================================================================================== AB inputs
def round2_plain_probe_set() -> list[str]:
    """Round 2's plain-baseline probe tasks (``round2.run_A``: ``S[52:87]``, ``S`` = sorted sales dev names
    shuffled with ``random.Random(0)``; PREREG_round2.md). Recomputed the same way, read-only."""
    from swm2.envs.ab import dev_task_names
    names = sorted(x for x in dev_task_names() if x.startswith("sales."))
    random.Random(0).shuffle(names)
    return names[52:87]


def compute_dev_apps() -> dict[str, list[str]]:
    """AB venv only. Service names per dev task (no assertions are read; no task text is kept)."""
    from swm2.envs.ab import AB_ROOT, ABDev, dev_task_names
    if str(AB_ROOT) not in sys.path:
        sys.path.insert(0, str(AB_ROOT))
    from automationbench.runner import compute_allowed_services, strip_none_values  # noqa: PLC0415
    names = dev_task_names()
    dev = ABDev(names)  # refuses any reserved name
    out = {}
    for n in names:
        info = dev.row(n)["info"]
        out[n] = sorted(compute_allowed_services(strip_none_values(info["initial_state"]), [],
                                                 info.get("zapier_tools") or []))
    return out


def make_ab_partition(apps: dict[str, list[str]], *, seed: int = SEED, n_learn: int = 100, n_test: int = 100,
                      prefer_round2: bool = True) -> dict[str, Any]:
    from swm2.envs.ab import AB_UNSATISFIABLE_DEV_TASKS, dev_task_names
    names = dev_task_names()
    missing = sorted(set(names) - set(apps))
    if missing:
        raise SystemExit(f"dev_apps.json lacks {len(missing)} dev names: rerun `partition.py apps`")
    r2set = round2_plain_probe_set() if prefer_round2 else []
    p = build(names, apps, seed=seed, n_learn=n_learn, n_test=n_test, exclude=AB_UNSATISFIABLE_DEV_TASKS,
              prefer_test=r2set)
    ref = build(names, apps, seed=seed, n_learn=n_learn, n_test=n_test, exclude=AB_UNSATISFIABLE_DEV_TASKS)
    ov = sorted(set(p["test_dev"]) & set(r2set))
    overlap = {"source": "round 2 plain baseline: round2.run_A probes S[52:87] (35 sales dev tasks, 3 reps, R2.0, "
                         "ds-flash thinking off); results/p2_dev/acceptance/PREREG_round2.md",
               "round2_set_size": len(r2set), "in_test_dev": len(ov), "tasks": ov,
               "round2_set_in_learn": len(set(p["learn"]) & set(r2set)),
               "balance_with_preference": balance(p, apps),
               "balance_without_preference_same_seed": balance(ref, apps),
               "test_dev_changed_vs_without_preference": len(set(p["test_dev"]) ^ set(ref["test_dev"])) // 2}
    srcs = {"dev_task_names": len(names), "dev_task_names_sha256": sha256_obj(sorted(names)),
            "dev_apps_sha256": sha256_obj(apps),
            "app_signature": "automationbench.runner.compute_allowed_services(initial_state, [], zapier_tools)"}
    return finish(p, apps, overlap=overlap, sources=srcs)


def load(path: Path = PARTITION, *, verify: bool = True) -> dict[str, Any]:
    p = json.loads(Path(path).read_text())
    if verify and p.get("sha256") != content_hash(p):
        raise SystemExit(f"{path}: sha256 does not match its content (edited after it was built?)")
    return p


def tiny(p: dict[str, Any], n_learn: int, n_test: int, seed: int = SEED) -> dict[str, Any]:
    """A small partition for dry runs: the first ``n_learn`` learn tasks (stream order) and ``n_test`` test tasks
    drawn systematically over domains (so a dry run touches several domains). Hash recomputed; ``parent`` links
    the full partition."""
    test = p["test_dev"]
    dom = sorted(test, key=lambda n: (domain_of(n), _h(seed, n)))
    k = min(n_test, len(dom))
    picks = sorted(dom[int(i * len(dom) / k)] for i in range(k)) if k else []
    out = {**p, "learn": p["learn"][:n_learn], "test_dev": picks,
           "practice_pool": p["practice_pool"][: max(0, n_learn)], "parent_sha256": p.get("sha256")}
    out["sha256"] = content_hash(out)
    return out


def pilot(p: dict[str, Any], n_learn: int = 10, n_test: int = 10, seed: int = SEED) -> dict[str, Any]:
    """The 10:00 UTC pilot: the first ``n_learn`` learn tasks (stream order) and ``n_test`` test tasks taken from the
    round-2 overlap of ``test_dev`` (ordered by sha256(seed:name)), so its no-memory baseline is round 2's plain
    arm (3 repetitions, imported) and no baseline episode is paid for. Hash recomputed; ``parent_sha256`` links the
    full partition."""
    ov = list((p.get("round2_plain_overlap") or {}).get("tasks") or [])
    test = sorted(sorted(set(ov) & set(p["test_dev"]), key=lambda n: _h(seed, n))[:n_test])
    if len(test) < n_test:
        raise SystemExit(f"pilot: only {len(test)} round-2 overlap tasks in test_dev")
    out = {**p, "method": p["method"] + " | pilot: first learn tasks, test from the round-2 overlap",
           "learn": p["learn"][:n_learn], "test_dev": test, "practice_pool": [], "parent_sha256": p.get("sha256")}
    out["sha256"] = content_hash(out)
    return out


# ============================================================================================== CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["apps", "build", "verify", "summary"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--learn", type=int, default=100)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--no-round2-overlap", action="store_true")
    ap.add_argument("--apps", default=str(DEV_APPS))
    ap.add_argument("--out", default=str(PARTITION))
    a = ap.parse_args(argv)
    if a.cmd == "apps":
        apps = compute_dev_apps()
        atomic_write(Path(a.apps), json.dumps({"format": "neo_ab.dev_apps/1", "sha256": sha256_obj(apps),
                                               "note": "service names per AB dev task (compute_allowed_services "
                                                       "without assertions); no task text",
                                               "apps": apps}, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"tasks": len(apps), "apps": len({x for v in apps.values() for x in v})}))
        return 0
    apps_doc = json.loads(Path(a.apps).read_text())
    apps = apps_doc["apps"]
    if apps_doc.get("sha256") != sha256_obj(apps):
        raise SystemExit("dev_apps.json: sha256 does not match")
    if a.cmd == "build":
        p = make_ab_partition(apps, seed=a.seed, n_learn=a.learn, n_test=a.test,
                              prefer_round2=not a.no_round2_overlap)
        atomic_write(Path(a.out), json.dumps(p, indent=1) + "\n")
        print(json.dumps({"sha256": p["sha256"], "counts": p["summary"]["counts"],
                          "round2_overlap": p["round2_plain_overlap"]["in_test_dev"]}))
        return 0
    p = load(Path(a.out))
    from swm2.envs.ab import dev_task_names, is_dev
    errs = check(p, all_names=dev_task_names(), is_dev=is_dev)
    rebuilt = make_ab_partition(apps, seed=p["seed"], n_learn=len(p["learn"]), n_test=len(p["test_dev"]),
                                prefer_round2=bool(p.get("round2_plain_overlap")))
    if rebuilt["sha256"] != p["sha256"]:
        errs.append("rebuilding from dev_apps.json and the seed gives a different partition")
    if a.cmd == "verify":
        print(json.dumps({"sha256": p["sha256"], "ok": not errs, "errors": errs}))
        return 1 if errs else 0
    print(json.dumps({"sha256": p["sha256"], "errors": errs, **{k: p["summary"][k] for k in (
        "counts", "by_domain", "balance_learn_vs_test")}, "round2_overlap": {
        k: v for k, v in p["round2_plain_overlap"].items() if k != "tasks"}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
