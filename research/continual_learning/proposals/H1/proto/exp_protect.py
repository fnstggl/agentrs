"""E9: structural (bit-exact) retention in the routed block memory (PROPOSAL.md T7).

Part A (protected blocks): store facts, protect the blocks that hold a chosen set of facts, then stream 1,000,000 new
facts. Samples routed to protected blocks are rejected; after every chunk the protected facts are re-predicted and
compared BIT-FOR-BIT with their pre-stream predictions, and the protected block statistics are checksummed.
Part B (no protection, structured shift): a new task whose inputs all fall in 1/4 of the routing cells (router bits
0 and 1 forced to 1). Old facts in the other cells must be bit-identical WITHOUT any protection, and facts in touched
cells change exactly as joint ridge prescribes.
"""
from __future__ import annotations

import time

import common  # noqa: F401
import numpy as np

from common import save_json
from hdam import RoutedBlockMemory

IN = 64


def bits_of(p):
    return np.ascontiguousarray(p).view(np.int64)


def part_a(seed=0, n_store=20000, n_stream=1_000_000, chunk=10000):
    r = np.random.default_rng(seed)
    L = RoutedBlockMemory(IN, 1, 8, 256, "relu", 1e-3, seed)          # D = 65,536
    X = r.standard_normal((n_store, IN)); Y = r.standard_normal((n_store, 1))
    L.observe(X, Y)
    blk = L.router(X)
    prot_blocks = np.unique(blk)[:32]
    sel = np.isin(blk, prot_blocks)
    Xp = X[sel]
    L.protect(prot_blocks)
    p0 = bits_of(L.predict(Xp))
    p0_single = bits_of(np.concatenate([L.predict(Xp[i:i + 1]) for i in range(len(Xp))]))
    cs0 = L.block_checksums(prot_blocks)
    flips, checks, cs_bad = 0, 0, 0
    t0 = time.time()
    for s in range(0, n_stream, chunk):
        Xn = r.standard_normal((chunk, IN)); Yn = r.standard_normal((chunk, 1))
        L.observe(Xn, Yn)
        p = bits_of(L.predict(Xp))
        flips += int((p != p0).sum()); checks += p0.size
        cs_bad += sum(a != b for a, b in zip(L.block_checksums(prot_blocks), cs0))
    p_single = bits_of(np.concatenate([L.predict(Xp[i:i + 1]) for i in range(len(Xp))]))
    rec = {"D": L.D, "n_protected_facts": int(sel.sum()), "n_protected_blocks": len(prot_blocks),
           "n_stream": n_stream, "rejected_samples": L.rejected, "bit_checks": checks, "bit_mismatches": flips,
           "checksum_mismatches": int(cs_bad), "single_query_bit_identical_after": bool((p_single == p0_single).all()),
           "batch_vs_single_bit_identical": bool((p0_single == p0).all()),
           "rule_of_three_95pct_upper_per_check": 3.0 / checks, "wall_s": time.time() - t0}
    print(rec, flush=True)
    return rec


def part_b(seed=0, n_old=20000, n_new=5000):
    r = np.random.default_rng(seed + 1)
    L = RoutedBlockMemory(IN, 1, 8, 256, "relu", 1e-3, seed)
    X = r.standard_normal((n_old, IN)); Y = r.standard_normal((n_old, 1))
    L.observe(X, Y)
    p0 = L.predict(X)
    # new task: rejection-sample inputs whose first two router bits are 1 (a quarter of all cells)
    P = L.router.P
    Xn = []
    while sum(len(a) for a in Xn) < n_new:
        c = r.standard_normal((4 * n_new, IN)) + 0.5 * (P[:, 0] + P[:, 1])      # also shifted in distribution
        ok = ((c @ P[:, 0]) > 0) & ((c @ P[:, 1]) > 0)
        Xn.append(c[ok])
    Xn = np.concatenate(Xn)[:n_new]
    Yn = np.sin(Xn[:, :1]) + r.standard_normal((n_new, 1))                   # a different mapping
    L.observe(Xn, Yn)
    p1 = L.predict(X)
    untouched = L.interference_free_mask(X, Xn)
    same = (bits_of(p1) == bits_of(p0)).ravel()
    rec = {"frac_old_facts_in_untouched_cells": float(untouched.mean()),
           "untouched_all_bit_identical": bool(same[untouched].all()),
           "touched_frac_changed": float((~same[~untouched]).mean()),
           "touched_rms_change": float(np.sqrt(np.mean((p1 - p0)[~untouched] ** 2))),
           "touched_rms_err_before": float(np.sqrt(np.mean((p0 - Y)[~untouched] ** 2))),
           "touched_rms_err_after": float(np.sqrt(np.mean((p1 - Y)[~untouched] ** 2)))}
    print(rec, flush=True)
    return rec


if __name__ == "__main__":
    out = {"A": [part_a(s) for s in range(3)], "B": [part_b(s) for s in range(3)]}
    save_json("E9_protect.json", out)
