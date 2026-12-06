"""Throughput of the batched JAX backend vs batch size, XLA host-device count and config (CPU only).

    cd crucible6 && PYTHONPATH=src /workspace/venvs/crucible/bin/python bench/bench_jaxb.py \
        --cores 96-103 --wide-cores 96-111 [--quick] [--check] [--out bench/results/jaxb_<date>.json]

With `--interleave-configs` every (config, B, chunk) is compiled first and their timed calls are interleaved, so
config-to-config comparisons (e.g. v3 vs v4) see the same load drift on the shared host.

The parent process only orchestrates: every measurement runs in a child process pinned with `taskset` to the given
cores (`--xla_force_host_platform_device_count` must be set before jax is imported, so each device count is its
own process). Modes (same workload in all):

  * d1_c{n}    one XLA device on n cores (XLA's CPU runtime decides its own intra-op threading)
  * d{n}_c{n}  n XLA host devices on the same n cores; the world axis is split over the devices with shard_map
               (no cross-device communication: worlds are independent)

Workload: worlds from `crucible6.gen.generate` / `initial_state` (min(B, 64) distinct generated worlds tiled to B),
agents given 1,000,000 energy and an energy cap of 2**30 so that no agent dies and every agent slot acts every tick (alive_fraction_at_end is recorded), uniformly random valid actions pre-generated on
the devices (time-major [T, B, A]), `jaxb.batch_rollout(..., keep_events=False, chunk=c)` for each `--chunks`
setting (none = all of a device's worlds vmapped at once; auto = sequential cache-sized world groups, the default of
the API). Reported per (config, B, mode, chunk):
compile time (lower + compile) separately from steady state; steady state = best of `reps` timed calls of T ticks
after one warm-up call. env ticks/s = B * T / time; agent decisions/s = ticks/s * n_agents (agent slots).
The reference backend (`crucible6.ref.step`, numpy, one process on one core) is measured on the same workload.
Wall time is measurement metadata only; nothing here touches world state semantics.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")

# agent_energy_cap is raised (and agents start with BENCH_ENERGY) so that no agent dies during the timed calls: every
# agent slot is a live decision (review C6-M-1: with the default cap of 2,000 REACT clamped the 100,000 start energy
# and small-B rows ended with every agent dead). The transition cost does not depend on these values (branch-free).
BENCH_ENERGY = 1_000_000
BENCH_CAP = 1 << 30
CONFIGS = {
    "default_32x32_a4": dict(agent_energy_cap=BENCH_CAP),
    "large_64x64_a16": dict(height=64, width=64, n_agents=16, agent_energy_cap=BENCH_CAP),
    # contract v2 worlds (all CORE layers on, defaults; EXEC off): worlds from jaxb.worlds.stress_world_v2 until the
    # v2 generator exists; actions uniform over the full v2 action space
    "default_32x32_a4_v2": dict(agent_energy_cap=BENCH_CAP, m2=True),
    "large_64x64_a16_v2": dict(height=64, width=64, n_agents=16, agent_energy_cap=BENCH_CAP, m2=True),
}
# agent-count scaling (M3): 32x32 worlds with 4 / 16 / 64 agents for v1, v2 (all CORE layers) and v3 (v2 base + the
# communication layer with its defaults: parallel channel B = 2, range 3, line of sight, TRANSFER, pooled PUSH)
for _a in (4, 16, 64):
    CONFIGS[f"v1_32x32_a{_a}"] = dict(n_agents=_a, agent_energy_cap=BENCH_CAP)
    CONFIGS[f"v2_32x32_a{_a}"] = dict(n_agents=_a, agent_energy_cap=BENCH_CAP, m2=True)
    CONFIGS[f"v3_32x32_a{_a}"] = dict(n_agents=_a, agent_energy_cap=BENCH_CAP, m2=True, m3=True)
    # v4 (M4): the v3 world plus the experiment interface with its defaults (MEASURE, records L_rec = 16, speech
    # FIFO); uniform actions now include MEASURE(q) / INSCRIBE / READ / VERIFY
    CONFIGS[f"v4_32x32_a{_a}"] = dict(n_agents=_a, agent_energy_cap=BENCH_CAP, m2=True, m3=True, m4=True)
    # the same v4 world driven by uniform actions over the v3 ids only (the v3 workload's action mix, e.g. the same
    # PUSH rate): isolates the cost of carrying the v4 machinery (records in the PUSH windows, FIFO) from the mix
    CONFIGS[f"v4v3ids_32x32_a{_a}"] = dict(n_agents=_a, agent_energy_cap=BENCH_CAP, m2=True, m3=True, m4=True,
                                           v3_ids=True)
    # sequential (v2) PUSH instead of the pooled one, as the M4 families use (gen.families4: push_pool=False)
    CONFIGS[f"v3seq_32x32_a{_a}"] = dict(n_agents=_a, agent_energy_cap=BENCH_CAP, m2=True, m3="seq")
    CONFIGS[f"v4seq_32x32_a{_a}"] = dict(n_agents=_a, agent_energy_cap=BENCH_CAP, m2=True, m3="seq", m4=True)
V1_CONFIGS = "default_32x32_a4,large_64x64_a16"


def make_cfg(name):
    from crucible6.jaxb import m2spec, m3spec, m4spec
    kw = dict(CONFIGS[name])
    kw.pop("v3_ids", None)
    m2 = m2spec.M2Config() if kw.pop("m2", False) else None
    m3v = kw.pop("m3", False)
    m3 = m3spec.M3Config(push_pool=False) if m3v == "seq" else (m3spec.M3Config() if m3v else None)
    m4 = m4spec.M4Config() if kw.pop("m4", False) else None
    return m4spec.make_cfg(m2=m2, m3=m3, m4=m4, **kw)


def n_action_ids(cfg_name, cfg) -> int:
    """Uniform actions are drawn over [0, n): every id of the world, or only the v3 ids for v4v3ids configs."""
    from crucible6 import schema
    return schema.v3_n_actions(cfg) if CONFIGS[cfg_name].get("v3_ids") else schema.n_actions(cfg)


def make_world(cfg, seed):
    """(params, state) of a benchmark world: gen for v1 configs, v2 stress worlds for v2 configs."""
    import numpy as np
    from crucible6 import gen
    from crucible6.jaxb import m2spec, m3spec, worlds
    if m3spec.is_v3(cfg):
        p = gen.generate(cfg, seed)                       # v3 / v4 generator (CD)
        s = gen.initial_state(cfg, p, seed)
    elif m2spec.is_v2(cfg):
        p, s = worlds.stress_world_v2(cfg, seed)
    else:
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
    s = dict(s, agent_energy=np.full(cfg.n_agents, BENCH_ENERGY, np.int32), agent_alive=np.ones(cfg.n_agents, np.int32))
    return p, s
AUTO_REGRESSION_LIMIT = 0.8      # --check fails if chunk=auto runs below this fraction of chunk=none (noise ~+-20%)


def _cpu_list(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _ticks_for(B: int, cfg_name: str, quick: bool) -> int:
    budget = 1024 if ("64x64" in cfg_name or cfg_name.endswith("a64")) else 4096   # world-ticks per timed call
    T = max(10, min(400, budget // B))
    return max(5, T // 4) if quick else T


# ---------------------------------------------------------------- child: one process = one device count
def child(args) -> None:
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P

    from crucible6 import gen, jaxb
    from crucible6.config import WorldConfig
    from crucible6.jaxb import m2spec
    from crucible6.jaxb.core import _chunk_size

    try:
        shard_map = jax.shard_map
    except AttributeError:                                   # older jax
        from jax.experimental.shard_map import shard_map

    D = jax.device_count()
    jobs = []
    for cfg_name in args.configs.split(","):
        cfg = make_cfg(cfg_name)
        n_distinct = 64
        worlds = []
        for j in range(n_distinct):
            p, s = make_world(cfg, 7000 + j)
            worlds.append((jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)))
        for B in [int(b) for b in args.batches.split(",")]:
            if B % D and B < D:
                print(json.dumps({"config": cfg_name, "B": B, "devices": D, "skipped": f"B < devices"}), flush=True)
                continue
            if B % D:
                print(json.dumps({"config": cfg_name, "B": B, "devices": D, "skipped": "B % devices != 0"}),
                      flush=True)
                continue
            T = _ticks_for(B, cfg_name, args.quick)
            Pw = jaxb.stack([worlds[b % n_distinct][0] for b in range(B)])
            Sw = jaxb.stack([worlds[b % n_distinct][1] for b in range(B)])
            rng = np.random.default_rng(B)
            from crucible6.jaxb import m3spec
            acts = rng.integers(0, n_action_ids(cfg_name, cfg), (T, B, cfg.n_agents)).astype(np.int32)
            Bw = m3spec.bandwidth(cfg)
            utt = (rng.integers(0, cfg.n_symbols + 1, (T, B, cfg.n_agents, Bw)).astype(np.int32) if Bw else None)

            if D == 1:
                put = jax.device_put
                Pd, Sd, Ad = put(Pw), put(Sw), put(jnp.asarray(acts))
                Ud = None if utt is None else put(jnp.asarray(utt))
            else:
                from jax.sharding import NamedSharding
                mesh = Mesh(np.array(jax.devices()), ("w",))
                sh_w = NamedSharding(mesh, P("w"))
                Pd = jax.device_put(Pw, sh_w)
                Sd = jax.device_put(Sw, sh_w)
                Ad = jax.device_put(jnp.asarray(acts), NamedSharding(mesh, P(None, "w")))
                Ud = None if utt is None else jax.device_put(jnp.asarray(utt), NamedSharding(mesh, P(None, "w")))
            variants = []
            for chunk_arg in args.chunks.split(","):
                chunk = None if chunk_arg == "none" else (chunk_arg if chunk_arg == "auto" else int(chunk_arg))
                variants.append(dict(cfg_name=cfg_name, cfg=cfg, B=B, T=T, name=chunk_arg, chunk=chunk,
                                     args=(Pd, Sd, Ad) if Ud is None else (Pd, Sd, Ad, Ud),
                                     comp=_compile(cfg, Pd, Sd, Ad, chunk, mesh if D > 1 else None, shard_map, Ud)))
            if args.interleave_configs:
                jobs += variants                     # timed after every config is compiled
            else:
                _time_and_emit(variants, args.reps, D)
    if args.interleave_configs:
        _time_and_emit(jobs, args.reps, D)


def _time_and_emit(variants: list, reps: int, D: int) -> None:
    """Timed calls of the variants are INTERLEAVED (v1, v2, ..., v1, v2, ...) so load drift on the shared host hits
    every variant alike; each variant carries its own state forward. Variants are the chunk settings of one
    (config, B), or with --interleave-configs every (config, B, chunk) of the run."""
    import numpy as np
    import jax
    from crucible6.jaxb.core import _chunk_size
    for v in variants:
        v["state"], v["times"] = v["comp"][3], []
    for _ in range(reps):
        for v in variants:
            Pd, _, Ad = v["args"][:3]
            rest = v["args"][3:]
            t0 = time.perf_counter()
            v["state"] = v["comp"][0](Pd, v["state"], Ad, *rest)
            jax.block_until_ready(v["state"])
            v["times"].append(time.perf_counter() - t0)
    for v in variants:
        cfg, B, T = v["cfg"], v["B"], v["T"]
        _, t_compile, t_first, _ = v["comp"]
        best = min(v["times"])
        alive = float(np.asarray(v["state"]["agent_alive"]).mean())
        tps = B * T / best
        wpc = _chunk_size(B // D, v["chunk"], cfg, n_devices=D)
        print(json.dumps({
            "config": v["cfg_name"], "height": cfg.height, "width": cfg.width, "n_agents": cfg.n_agents,
            "n_species": cfg.chemistry.n_species, "R_max": cfg.chemistry.n_reactions, "B": B, "devices": D,
            "chunk": v["name"], "worlds_per_chunk": wpc, "chunked": wpc < B // D,
            "T_per_call": T, "reps": reps, "compile_s": round(t_compile, 3),
            "first_call_s": round(t_first, 4), "steady_call_s_best": round(best, 5),
            "steady_call_s_all": [round(x, 5) for x in v["times"]],
            "env_ticks_per_s": round(tps, 1), "agent_decisions_per_s": round(tps * cfg.n_agents, 1),
            "alive_agent_decisions_per_s_lower_bound": round(tps * cfg.n_agents * alive, 1),
            "us_per_world_tick": round(1e6 / tps, 2), "alive_fraction_at_end": round(alive, 3),
        }), flush=True)


def _compile(cfg, Pd, Sd, Ad, chunk, mesh, shard_map, Ud=None):
    """jit + compile batch_rollout (shard_map over host devices when mesh is given); returns (compiled, compile
    seconds, first-call seconds, state after the first call)."""
    import jax
    from jax.sharding import PartitionSpec as P
    from crucible6 import jaxb

    if Ud is None:
        def roll(Pb, Sb, Ab):                # per device: its B // D worlds, the public batch_rollout
            return jaxb.batch_rollout(cfg, Pb, Sb, Ab, keep_events=False, chunk=chunk)[0]
    else:
        def roll(Pb, Sb, Ab, Ub):            # v3 parallel channel: utterances [T, B, A, Bw]
            return jaxb.batch_rollout(cfg, Pb, Sb, Ab, Ub, keep_events=False, chunk=chunk)[0]

    if mesh is None:
        fn = jax.jit(roll)
    else:
        in_specs = (P("w"), P("w"), P(None, "w")) + (() if Ud is None else (P(None, "w"),))
        specs = dict(mesh=mesh, in_specs=in_specs, out_specs=P("w"))
        try:                                         # worlds are independent: no replication checks needed
            sm = shard_map(roll, check_vma=False, **specs)
        except TypeError:
            sm = shard_map(roll, check_rep=False, **specs)
        fn = jax.jit(sm)
    args = (Pd, Sd, Ad) if Ud is None else (Pd, Sd, Ad, Ud)
    t0 = time.perf_counter()
    compiled = fn.lower(*args).compile()
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    S1 = compiled(*args)
    jax.block_until_ready(S1)
    return compiled, t_compile, time.perf_counter() - t0, S1


def _ref_accepts_v2() -> bool:
    try:
        from crucible6.ref import step2  # noqa: F401
    except ImportError:
        return False
    return True


def child_ref(args) -> None:
    import numpy as np
    from crucible6 import gen, ref
    from crucible6.config import WorldConfig
    for cfg_name in args.configs.split(","):
        if (CONFIGS[cfg_name].get("m2") or CONFIGS[cfg_name].get("m3")) and not _ref_accepts_v2():
            print(json.dumps({"config": cfg_name, "backend": "ref", "skipped": "ref does not accept v2 worlds yet"}),
                  flush=True)
            continue
        cfg = make_cfg(cfg_name)
        n = args.ref_ticks if cfg_name.startswith("default") else max(50, args.ref_ticks // 4)
        rates = []
        for j in range(3):
            p, s = make_world(cfg, 7000 + j)
            from crucible6.jaxb import m3spec
            acts = np.random.default_rng(j).integers(0, n_action_ids(cfg_name, cfg), (n, cfg.n_agents)).astype(np.int32)
            Bw = m3spec.bandwidth(cfg)
            utt = np.random.default_rng(j).integers(0, cfg.n_symbols + 1, (n, cfg.n_agents, Bw)).astype(np.int32)
            t0 = time.perf_counter()
            for t in range(n):
                s, _ = (ref.step(cfg, p, s, acts[t]) if not Bw else ref.step(cfg, p, s, acts[t], utter=utt[t]))
            rates.append(n / (time.perf_counter() - t0))
        print(json.dumps({"config": cfg_name, "backend": "ref", "ticks_timed_per_world": n, "worlds": 3,
                          "env_ticks_per_s_best": round(max(rates), 1),
                          "env_ticks_per_s_all": [round(r, 1) for r in rates],
                          "agent_decisions_per_s_best": round(max(rates) * cfg.n_agents, 1)}), flush=True)


# ---------------------------------------------------------------- parent: orchestration + hardware record
def _run_child(mode_args: list[str], cores: str, devices: int, threads: int) -> list[dict]:
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "PYTHONPATH": SRC,
        "OMP_NUM_THREADS": str(min(16, threads)), "MKL_NUM_THREADS": str(min(16, threads)),
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={devices} --xla_cpu_multi_thread_eigen=true",
    })
    cmd = ["taskset", "-c", cores, sys.executable, os.path.abspath(__file__)] + mode_args
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"child failed ({cmd}):\n{out.stderr[-4000:]}")
    rows = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    return rows


def _hardware(cores_used: list[str]) -> dict:
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    info = {}
    for line in lscpu.splitlines():
        k, _, v = line.partition(":")
        if k.strip() in ("Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)",
                         "L2 cache", "L3 cache", "NUMA node0 CPU(s)", "NUMA node1 CPU(s)", "Flags"):
            info[k.strip()] = v.strip() if k.strip() != "Flags" else " ".join(
                f for f in v.split() if f.startswith(("avx", "fma")))
    info["cores_used"] = cores_used
    info["loadavg_at_start"] = open("/proc/loadavg").read().split()[:3]
    info["note"] = ("shared machine: other workloads run on the same host, pinned cores may be shared with them; "
                    "numbers are best-of-reps on a loaded host, not an isolated machine")
    return info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--child-ref", action="store_true")
    ap.add_argument("--configs", default=V1_CONFIGS, help=f"comma list of {list(CONFIGS)}")
    ap.add_argument("--batches", default="1,16,64,256,1024")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--chunks", default="none,auto", help="batch_rollout chunk settings to measure")
    ap.add_argument("--quick", action="store_true", help="fewer ticks per call (smoke run)")
    ap.add_argument("--interleave-configs", action="store_true",
                    help="compile every (config, B, chunk) first, then interleave all their timed calls (comparisons "
                         "between configs on a shared host)")
    ap.add_argument("--cores", default="96-103", help="narrow core set: d1 and d{n} on the same cores")
    ap.add_argument("--wide-cores", default="96-111", help="wide core set for the d{n} wide mode ('' to skip)")
    ap.add_argument("--ref-core", default="100")
    ap.add_argument("--ref-ticks", type=int, default=600)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true",
                    help=f"exit 1 if chunk=auto < {AUTO_REGRESSION_LIMIT} x chunk=none in any measured setting")
    args = ap.parse_args(argv)
    if args.child:
        return child(args)
    if args.child_ref:
        return child_ref(args)

    import jax                                    # version only (parent never computes)
    narrow, wide = _cpu_list(args.cores), (_cpu_list(args.wide_cores) if args.wide_cores else [])
    base = ["--configs", args.configs, "--batches", args.batches, "--reps", str(args.reps),
            "--chunks", args.chunks] + \
        (["--quick"] if args.quick else []) + (["--interleave-configs"] if args.interleave_configs else [])
    modes = [(f"d1_c{len(narrow)}", args.cores, 1, len(narrow)),
             (f"d{len(narrow)}_c{len(narrow)}", args.cores, len(narrow), len(narrow))]
    if wide:
        modes.append((f"d{len(wide)}_c{len(wide)}", args.wide_cores, len(wide), len(wide)))
    started = datetime.datetime.now(datetime.timezone.utc)
    hw = _hardware([m[1] for m in modes] + [args.ref_core])
    results = {"schema": "crucible6.bench.jaxb/1", "started_utc": started.isoformat(timespec="seconds"),
               "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                             cwd=HERE).stdout.strip(),
               "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "bench"],
                                                capture_output=True, text=True, cwd=os.path.dirname(HERE)
                                                ).stdout.strip()),
               "jax": jax.__version__, "jaxlib": __import__("jaxlib").__version__,
               "numpy": __import__("numpy").__version__, "python": platform.python_version(),
               "hardware": hw, "workload": __doc__.split("Workload:")[1].split("The reference")[0].strip(),
               "modes": {}, "ref": []}
    for name, cores, D, n in modes:
        print(f"[bench] mode {name} on cores {cores} ...", flush=True)
        rows = _run_child(["--child"] + base, cores, D, n)
        for r in rows:
            r["mode"], r["cores"] = name, cores
            if "env_ticks_per_s" in r:
                print(f"  {r['config']:<18} B={r['B']:>5} D={D:>2} chunk={r['chunk']:<4}: "
                      f"{r['env_ticks_per_s']:>12,.0f} ticks/s  "
                      f"{r['agent_decisions_per_s']:>13,.0f} decisions/s  compile {r['compile_s']:.1f}s", flush=True)
        results["modes"][name] = rows
    print(f"[bench] ref on core {args.ref_core} ...", flush=True)
    results["ref"] = _run_child(["--child-ref", "--configs", args.configs, "--ref-ticks", str(args.ref_ticks)],
                                args.ref_core, 1, 1)
    for r in results["ref"]:
        if "env_ticks_per_s_best" in r:
            print(f"  ref {r['config']:<18}: {r['env_ticks_per_s_best']:,.0f} ticks/s", flush=True)
    ratios, bad = [], []
    for name, rows in results["modes"].items():
        by = {(r["config"], r["B"], r.get("chunk")): r for r in rows if "env_ticks_per_s" in r}
        for (cfg_name, B, ch), r in by.items():
            if ch == "auto" and (cfg_name, B, "none") in by and r.get("chunked"):     # identical programs: skip
                q = r["env_ticks_per_s"] / by[(cfg_name, B, "none")]["env_ticks_per_s"]
                item = {"mode": name, "config": cfg_name, "B": B, "worlds_per_chunk": r.get("worlds_per_chunk"),
                        "auto_over_none": round(q, 3)}
                ratios.append(item)
                if q < AUTO_REGRESSION_LIMIT:
                    bad.append(item)
    results["auto_vs_none"] = ratios
    results["auto_regressions_below_limit"] = bad
    results["auto_regression_limit"] = AUTO_REGRESSION_LIMIT
    for item in ratios:
        print(f"  auto/none {item['mode']:<9} {item['config']:<18} B={item['B']:>5} "
              f"chunk={item['worlds_per_chunk']}: {item['auto_over_none']:.2f}", flush=True)
    results["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    out = args.out or os.path.join(HERE, "results", f"jaxb_{started.strftime('%Y%m%d')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[bench] wrote {out}")
    if args.check and bad:
        print(f"[bench] CHECK FAILED: chunk=auto below {AUTO_REGRESSION_LIMIT} x chunk=none in {bad}")
        sys.exit(1)


if __name__ == "__main__":
    main()
