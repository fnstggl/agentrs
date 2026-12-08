"""Independent recomputation of every target arm's start-parameter sha256 from the source files (reviewer code:
flax msgpack + numpy only; does not import crucible6 / l4_*)."""
import hashlib
import json
import sys

import numpy as np
from flax import serialization

R = "/workspace/crucible6-runs/l4"
SRC = {20: "src-A", 21: "src-A", 22: "src-A", 23: "src-B", 24: "src-B"}
SHUF = {20: "shuf-B", 21: "shuf-B", 22: "shuf-A", 23: "shuf-A", 24: "shuf-C"}


def sorted_tree(x):
    if isinstance(x, dict):
        return {k: sorted_tree(x[k]) for k in sorted(x)}
    return np.asarray(x)


def leaves(x, out):
    if isinstance(x, dict):
        for k in sorted(x):
            leaves(x[k], out)
    else:
        out.append(x)
    return out


def rebuild(x, it):
    if isinstance(x, dict):
        return {k: rebuild(x[k], it) for k in sorted(x)}
    return next(it)


def h(params) -> str:
    return hashlib.sha256(serialization.msgpack_serialize(sorted_tree(params))).hexdigest()


def learner_params(path):
    payload = serialization.msgpack_restore(open(path, "rb").read())
    hdr = json.loads(payload["header"])
    return payload["ls"]["params"], hdr


def permute(params, seed):
    lv = leaves(params, [])
    out = []
    for i, a in enumerate(lv):
        a = np.asarray(a)
        out.append(a.ravel()[np.random.default_rng(70_000 + 100 * seed + i).permutation(a.size)].reshape(a.shape))
    return rebuild(params, iter(out))


man = {a: json.load(open(f"{R}/t-{a}/manifest.json")) for a in ("ptft", "scratch", "permft", "shufft")}
man["l1ref20"] = json.load(open(f"{R}/t-l1ref-20/manifest.json"))
man["l1ref21"] = json.load(open(f"{R}/t-l1ref-21/manifest.json"))
res = {}
for s in (20, 21, 22, 23, 24):
    p_src, hdr = learner_params(f"{R}/{SRC[s]}/seed{s}/learner.msgpack")
    p_shuf, hdr2 = learner_params(f"{R}/{SHUF[s]}/seed{s}/learner.msgpack")
    init_bytes = open(f"{R}/{SRC[s]}/seed{s}/init_params.msgpack", "rb").read()
    init = serialization.msgpack_restore(init_bytes)
    n_src = int(sum(np.asarray(x).size for x in leaves(p_src, [])))
    n_leaves = len(leaves(p_src, []))
    mine = {"ptft": h(p_src), "scratch": h(init), "permft": h(permute(p_src, s)), "shufft": h(p_shuf)}
    rec = {a: man[a]["seeds"][str(s)]["start"]["start_params_sha256"] for a in mine}
    row = {a: (mine[a] == rec[a]) for a in mine}
    row["scratch_init_file_sha_eq_start"] = hashlib.sha256(init_bytes).hexdigest() == rec["scratch"]
    row["init_reserialised_eq_file"] = serialization.msgpack_serialize(sorted_tree(init)) == init_bytes
    if s in (20, 21):
        row["l1ref"] = man[f"l1ref{s}"]["seeds"][str(s)]["start"]["start_params_sha256"] == mine["scratch"]
    # sanity: permutation really changes every non-constant leaf, keeps multiset
    perm = leaves(permute(p_src, s), [])
    orig = leaves(p_src, [])
    row["perm_multiset_kept"] = all(np.array_equal(np.sort(np.ravel(a)), np.sort(np.ravel(b))) for a, b in zip(orig, perm))
    row["perm_changed_leaves"] = int(sum(not np.array_equal(a, b) for a, b in zip(orig, perm)))
    row["n_leaves"] = n_leaves
    row["n_params"] = n_src
    row["ptft_ne_shufft"] = mine["ptft"] != mine["shufft"]
    row["ptft_ne_init"] = mine["ptft"] != mine["scratch"]
    row["src_header_seed"] = hdr.get("seed")
    row["shuf_header_seed"] = hdr2.get("seed")
    res[s] = row
json.dump(res, sys.stdout, indent=1)
