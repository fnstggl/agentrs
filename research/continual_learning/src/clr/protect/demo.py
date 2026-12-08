"""A protected read path that exercises every closure element of DIRECTIVE Part 5 §17 (RES-F integrity experiments).

    x = [position index, raw features (d)]
    z    = (raw - norm_mean) / norm_std + pos_table[position]          input normalisation, positional table
    q    = enc(z) = z W_q + b_q                                         query encoder
    s    = q . route_w                                                  routing score
    e    = 1[s > config.route_threshold]                                routing threshold -> selected expert (bank)
    slot = argmax_j <q, keys_e[j]>   (gate: "top1"; "top1_masked" also requires lock_e[slot])   memory address
    v    = values_e[slot] * (1 + (sig_const[slot] mod 7) / 7)            sealed bank values (ALL of them), signature
                                                                        constants (stored, never regenerated)
    h    = (v + out_bias - running_mean) / sqrt(running_var + 1e-5)     output bias, running statistics
    l    = (h W_dec) * (1 - planner.discount * planner.horizon / 100)   output decoder, planner configuration
    p    = softmax(l / config.temperature)                              np.exp: numpy SIMD dispatch matters
    a    = action_ids[argmax l]                                         action semantics
    y    = [l, p, a]

Two kernels: `reader_kernel` is BLAS-free (elementwise products + row reductions: thread count cannot change its bits,
R2-PROT C-R2PROT-4) and `reader_kernel_blas` computes the encoder and decoder with `@` (BLAS: thread count and kernel
are part of the closure). Values are float64; integer tables int64.
"""
from __future__ import annotations

import numpy as np


def make_reader_values(seed: int = 0, d: int = 6, k: int = 8, n_pos: int = 16, n_slots: int = 32, out: int = 4,
                       n_act: int = 5) -> tuple:
    r = np.random.default_rng(seed)
    values = {
        "norm_mean": r.normal(0, 0.3, d), "norm_std": r.uniform(0.5, 1.5, d),
        "pos_table": r.normal(0, 0.2, (n_pos, d)),
        "W_q": r.normal(0, 1 / np.sqrt(d), (d, k)), "b_q": r.normal(0, 0.1, k),
        "route_w": r.normal(0, 1, k),
        "keys_0": r.normal(0, 1, (n_slots, k)), "keys_1": r.normal(0, 1, (n_slots, k)),
        "values_0": r.normal(0, 1, (n_slots, out)), "values_1": r.normal(0, 1, (n_slots, out)),
        "lock_0": (r.random(n_slots) < 0.5), "lock_1": (r.random(n_slots) < 0.5),
        "sig_const": r.integers(1, 2 ** 31 - 1, n_slots).astype(np.int64),
        "out_bias": r.normal(0, 0.1, out), "running_mean": r.normal(0, 0.1, out),
        "running_var": r.uniform(0.5, 2.0, out),
        "W_dec": r.normal(0, 1 / np.sqrt(out), (out, n_act)),
        "action_ids": r.permutation(np.arange(100, 100 + n_act)).astype(np.int64),
    }
    config = {"route_threshold": 0.0, "gate": "top1", "temperature": 0.7,
              "planner": {"horizon": 5, "discount": 0.9}}
    return values, config


def make_reader_inputs(seed: int, n: int, d: int = 6, n_pos: int = 16) -> np.ndarray:
    r = np.random.default_rng(seed)
    return np.concatenate([r.integers(0, n_pos, (n, 1)).astype(np.float64), r.normal(0, 1, (n, d))], 1)


def _rowdot(a: np.ndarray, W: np.ndarray) -> np.ndarray:
    """a (n, p) times W (p, m) without BLAS: elementwise products and a reduction over p per row."""
    return (a[:, :, None] * W[None, :, :]).sum(axis=1)


def _reader(values, config, x, blas: bool):
    pos = x[:, 0].astype(np.int64)
    raw = x[:, 1:]
    z = (raw - values["norm_mean"]) / values["norm_std"] + values["pos_table"][np.clip(pos, 0, len(values["pos_table"]) - 1)]
    q = (z @ values["W_q"] if blas else _rowdot(z, values["W_q"])) + values["b_q"]
    s = (q * values["route_w"]).sum(axis=1)
    e = s > float(config["route_threshold"])
    n_slots = values["keys_0"].shape[0]
    v = np.zeros((len(x), values["values_0"].shape[1]))
    for b in (0, 1):
        idx = np.flatnonzero(e == bool(b))
        if not len(idx):
            continue
        sc = (q[idx, None, :] * values[f"keys_{b}"][None, :, :]).sum(axis=2)           # (n_b, n_slots)
        slot = sc.argmax(axis=1)
        vb = values[f"values_{b}"][slot]
        if config["gate"] == "top1_masked":
            vb = np.where(values[f"lock_{b}"][slot][:, None], vb, 0.0)
        elif config["gate"] != "top1":
            raise ValueError(f"unknown gate {config['gate']!r}")
        scale = 1.0 + (values["sig_const"][slot % n_slots] % 7).astype(np.float64) / 7.0
        v[idx] = vb * scale[:, None]
    h = (v + values["out_bias"] - values["running_mean"]) / np.sqrt(values["running_var"] + 1e-5)
    pl = config["planner"]
    l = (h @ values["W_dec"] if blas else _rowdot(h, values["W_dec"])) * (1.0 - pl["discount"] * pl["horizon"] / 100.0)
    t = l / float(config["temperature"])
    t = t - t.max(axis=1, keepdims=True)
    p = np.exp(t)
    p = p / p.sum(axis=1, keepdims=True)
    a = values["action_ids"][l.argmax(axis=1)].astype(np.float64)
    return np.concatenate([l, p, a[:, None]], 1)


def reader_kernel(values, config, x):
    return _reader(values, config, x, blas=False)


def reader_kernel_blas(values, config, x):
    return _reader(values, config, x, blas=True)


# closure items a mutation experiment perturbs, by DIRECTIVE §17 class
MUTATION_TARGETS = {
    "protected_value_locked": ("value", "values_0", "locked"),
    "sealed_bank_unlocked_value": ("value", "values_1", "unlocked"),
    "query_encoder": ("value", "W_q", None),
    "routing_threshold": ("config", "route_threshold", None),
    "normalisation_statistic": ("value", "norm_std", None),
    "running_statistic": ("value", "running_var", None),
    "output_bias": ("value", "out_bias", None),
    "positional_table": ("value", "pos_table", None),
    "memory_address_keys": ("value", "keys_0", None),
    "signature_constants": ("value", "sig_const", None),
    "action_semantics": ("value", "action_ids", None),
    "output_decoder": ("value", "W_dec", None),
    "gate_rule": ("config", "gate", None),
    "planner_configuration": ("config", "planner", None),
    "temperature": ("config", "temperature", None),
}
