"""C9-style comparison for v4: the reference env.observe v4 (numpy, workstream EL; written from contract v4 3.6 without
reading jaxb's version) equals jaxb.observe_v3.observe_batch on v4 worlds (WS-M; contract 3.6 appended there): same
support and |diff| <= 1e-6, on states played with ref.step (MEASURE / INSCRIBE / READ-heavy random actions and
utterances) plus perturbed copies (readings with negative and > 2^24 values, records on many cells, reads), for
profiles with and without marks / radius, record lengths 4 and 16, and the emit channel."""
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import gen, jaxb, ref, schema  # noqa: E402
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile as SP, WorldConfig  # noqa: E402
from crucible6.env.observe import observe  # noqa: E402
from crucible6.env.public import public_params, sensing_v3  # noqa: E402
from crucible6.jaxb import observe_v3  # noqa: E402

TOL = 1e-6


def _cfg(m3=None, **m4):
    return WorldConfig(height=12, width=12, n_agents=4, m2=M2Config(),
                       m3=m3 or M3Config(profiles=(SP(), SP(radius=1, marks=False), SP(radius=2, assay=True)),
                                         agent_profile=(0, 1, 2, 0)), m4=M4Config(**m4))


CASES = {
    "profiles_L16": _cfg(),
    "profiles_L4": _cfg(record_len=4),
    "unlimited_b3": _cfg(m3=M3Config(bandwidth=3, comm_range=-1, profiles=(SP(), SP(radius=2)),
                                     agent_profile=(0, 1, 0, 1)), record_len=6),
    "emit": _cfg(m3=M3Config.emit_control(comm_range=4), record_len=4),
}


def _states(cfg, seeds=(41, 42)):
    g = np.random.default_rng(3)
    Q, S, A = schema.n_quantities(cfg), cfg.n_symbols, cfg.n_agents
    Bw = schema.utter_bandwidth(cfg)
    out = []
    for seed in seeds:
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        s["agent_carry"][:] = np.minimum(s["agent_carry"] + 1, cfg.carry_cap)
        for t in range(1, 25):
            a = g.integers(0, schema.n_actions(cfg), A).astype(np.int32)
            u = g.random(A)
            a[u < 0.25] = schema.A_MOVE
            a[(u >= 0.25) & (u < 0.45)] = schema.a_measure(cfg, 0) + g.integers(0, Q, int(((u >= 0.25) & (u < 0.45)).sum()))
            a[(u >= 0.45) & (u < 0.6)] = schema.a_inscribe(cfg)
            a[(u >= 0.6) & (u < 0.75)] = schema.a_read(cfg)
            if Bw:
                utt = (g.integers(1, S + 1, (A, Bw)) * (g.random((A, Bw)) < .6)).astype(np.int32)
            else:
                a[(u >= 0.75) & (u < 0.9)] = schema.a_emit(cfg, 0) + g.integers(0, S, int(((u >= 0.75) & (u < 0.9)).sum()))
                utt = None
            s, _ = ref.step(cfg, p, s, a, utt)
            if t in (8, 16, 24):
                out.append((p, s))
        s2 = {k: np.array(v, copy=True) for k, v in s.items()}
        s2["agent_reading"][:] = np.stack([g.integers(0, Q + 2, A),
                                           np.array([-3, 2 ** 24 + 5, 0, -(2 ** 27)][:A])], 1)
        has = s2["cell_matter"].sum(-1) > 0
        rec = g.integers(0, S + 1, s2["cell_record"].shape) * (g.random(s2["cell_record"].shape) < .5)
        s2["cell_record"][:] = np.where(has[..., None], rec, 0)
        s2["agent_read"][:] = g.integers(0, S + 1, s2["agent_read"].shape)
        out.append((p, s2))
    return out


@pytest.mark.parametrize("name", list(CASES))
def test_c9_env_observe_v4_equals_jaxb(name):
    cfg = CASES[name]
    pairs = _states(cfg)
    rmax = max(p["rx_reactants"].shape[0] for p, _ in pairs)
    smax = max(p["src_y"].shape[0] for p, _ in pairs)
    P = jaxb.stack([jaxb.to_jax(cfg, p, rmax, smax) for p, _ in pairs])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in pairs])
    jx = observe_v3.observe_batch(cfg, P, S)
    names = {"grid": schema.obs_grid_channels(cfg), "vec": schema.obs_vec_fields(cfg)}
    seen = {"record": 0, "reading": 0, "read": 0}
    for b, (p, s) in enumerate(pairs):
        r = observe(np, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s))
        for key in ("grid", "vec"):
            a, j = r[key], np.asarray(jx[key])[b]
            assert a.shape == j.shape, f"{key} shape: env.observe {a.shape} vs jaxb {j.shape}"
            bad = (np.abs(a.astype(np.float64) - j.astype(np.float64)) > TOL) | ((a != 0) != (j != 0))
            if bad.any():
                idx = tuple(int(i) for i in np.argwhere(bad)[0])
                raise AssertionError(f"state {b} tick {int(s['tick'])} {key}{idx} ({names[key][idx[-1]]}): env.observe "
                                     f"{a[idx]!r} vs jaxb {j[idx]!r}; {int(bad.sum())} entries differ")
        seen["record"] += int(r["grid"][..., names["grid"].index("record")].sum())
        seen["reading"] += int(sum(r["vec"][..., i].sum() for i, n in enumerate(names["vec"]) if n.startswith("reading_bit")))
        seen["read"] += int(sum(r["vec"][..., i].sum() for i, n in enumerate(names["vec"]) if n.startswith("read_")))
    assert all(v > 0 for v in seen.values()), seen
