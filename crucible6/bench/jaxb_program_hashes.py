"""Hashes of the traced jaxb transition program per contract version (evidence that a change leaves earlier versions'
programs untouched).

    PYTHONPATH=<src tree> python bench/jaxb_program_hashes.py

For each config (v1, v2, v3 parallel with pooled PUSH, v3 emit with sequential PUSH and respawn, v4) it prints the
sha256 of the jaxpr text and of the lowered StableHLO of one `jaxb` step. Run it on two source trees (e.g. a
`git archive` of the previous commit and the working tree): equal hashes mean jax traces exactly the same program,
so throughput and bit-identity of that version cannot have changed. Tracing only; no timing, any core will do.
"""
from __future__ import annotations

import hashlib
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import jax  # noqa: E402

from crucible6 import gen, jaxb  # noqa: E402
from crucible6.config import M2Config, M3Config, WorldConfig  # noqa: E402
from crucible6.jaxb import core  # noqa: E402

DIMS = dict(height=16, width=16, n_agents=8)


def configs() -> dict:
    out = {"v1": WorldConfig(**DIMS),
           "v2": WorldConfig(m2=M2Config(), **DIMS),
           "v3_parallel_pooled": WorldConfig(m2=M2Config(), m3=M3Config(), **DIMS),
           "v3_emit_single_respawn": WorldConfig(m2=M2Config(), m3=M3Config(channel="emit", bandwidth=1,
                                                                             push_pool=False, respawn=True), **DIMS)}
    try:
        from crucible6.config import M4Config
        out["v4"] = WorldConfig(m2=M2Config(), m3=M3Config(), m4=M4Config(), **DIMS)
    except ImportError:
        pass
    return out


def program_hashes(cfg) -> dict:
    p = gen.generate(cfg, 3)
    s = gen.initial_state(cfg, p, 3)
    P, S = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
    a = np.zeros(cfg.n_agents, np.int32)
    par = cfg.m3 is not None and cfg.m3.channel == "parallel"
    if par:
        u = np.zeros((cfg.n_agents, cfg.m3.bandwidth), np.int32)
        f, args = (lambda P, S, a, u: core._step_impl(cfg, P, S, a, u)), (P, S, a, u)
    else:
        f, args = (lambda P, S, a: core._step_impl(cfg, P, S, a)), (P, S, a)
    jaxpr = str(jax.make_jaxpr(f)(*args))
    hlo = jax.jit(f).lower(*args).as_text()
    return {"jaxpr_sha256": hashlib.sha256(jaxpr.encode()).hexdigest(),
            "stablehlo_sha256": hashlib.sha256(hlo.encode()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps({"jax": jax.__version__, **{k: program_hashes(c) for k, c in configs().items()}}, indent=1))
