"""CPU diagnostic of published tw0. Run from the repository root.

This is an independent replay of disclosed synthetic development data. It
neither reads worker records nor launches a registered worker experiment.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "swm/experiments/swm3/v3"), str(ROOT / "swm/src")]
import twins as TW
from twins import B, BK, E


class CPU(torch.overrides.TorchFunctionMode):
    """Run the upstream factories with their tensor device set to CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if kw.get("device") == "cuda":
            kw = dict(kw, device="cpu")
        return func(*args, **kw)


def fixed():
    return BK.Rule(1., 6, .2, True, False, .4, .08, .6)


def bench(g, replies, index, key="tables"):
    with CPU():
        return B.bench(g, replies, index, tables=key)


def twins(seed=71, groups=128):
    with CPU():
        return TW.invent(seed, groups)


def donor_pairs(g, replies, key="tables"):
    """The two recipients in a pair share every input to BK.donors."""
    for name in ("donor_X", "donor_y", "slots", key, "k"):
        if not torch.equal(g[name][::2], g[name][1::2]):
            raise ValueError("unpaired " + name)
    return torch.cat([BK.donors(bench(g, replies, i, key)) for i in
                      torch.arange(0, len(replies), 2).split(8)]).repeat_interleave(2, 0)


def choose(logits, T):
    """Production MAP and two interventions that do not see privileged labels."""
    keep, edits, raw = logits[:, :1], logits[:, 1:-1], logits[:, -1:]
    family = torch.cat([keep, edits.logsumexp(1, keepdim=True), raw], 1).argmax(1)
    best = 1 + edits.argmax(1)
    pooled = torch.where(family == 1, best, family // 2 * (8 * T + 1))
    return logits.argmax(1), pooled, best


def audit_ids(g, i, state, T):
    """Use generator truth for diagnosis only. The predictive arms have no access."""
    h, r = state.belief, torch.arange(len(i))
    own, pooled, best = choose(h, T)
    edit = (own > 0) & (own <= 8 * T)
    node = (own - 1).clamp(0, 8 * T - 1) // (4 * T)
    ranks = h[:, 1:-1].reshape(-1, 2, T, 4)
    right = g["what"][i] == g["new"][i, None]
    true_node = g["node"][i]
    def correct(n):
        scores = ranks[r, n].amax(-1).masked_fill(~right, -torch.inf)
        return TW.oriented(h, n, scores.argmax(-1))
    swap = ranks[r ^ 1, node].amax(-1).argmax(-1)
    ids = dict(map=own, pooled=pooled, force_edit=best,
               force_node=1 + true_node * 4 * T + ranks[r, true_node].flatten(1).argmax(1),
               force_identity=correct(true_node),
               told=torch.where(edit, correct(node), own),
               swapped=torch.where(edit, TW.oriented(h, node, swap), own))
    # With trusted likelihood alone (before multiplying priors) which family wins?
    per = h[:, 1:-1].amax(1)
    rival = torch.maximum(h[:, 0] - math.log(.4), h[:, -1] - math.log(.2))
    margin = per - math.log(.4 / (8 * T)) - rival
    stats = dict(edit=edit, keep=own == 0, raw=own > 8 * T,
                 node_ok=edit & (node == true_node),
                 op_ok=edit & (node == true_node) & right[r, (own - 1).clamp_min(0) % (4 * T) // 4],
                 prior_flip=(~edit) & (margin > 0),
                 pooled_edit=(pooled > 0) & (pooled <= 8 * T))
    return ids, stats


@torch.no_grad()
def evaluate(g, R, y, i, nodes, sharper_nodes):
    """Matched six lots. Refit on 32 true labels for every arm."""
    b = bench(g, R, i)
    art, trace, s = B.go(b, fixed(), nodes=nodes)
    assert len(trace) == 6 and (b.sold == 6).all()
    ids, stats = audit_ids(g, i, s, b.T)
    assert torch.equal(ids["map"], art.change)
    assert torch.equal(ids["told"][~stats["edit"]], ids["map"][~stats["edit"]])
    assert (b.bought()[2].sum(1) == 32).all()
    outside = b.outside(b.asked).float()
    def grade(logp):
        v = -logp.clamp_min(math.log(1e-4)).gather(2, y[i, :, None]).squeeze(-1)
        return (v * outside).sum(1) / outside.sum(1)
    def fresh(a, env):
        return E.deploy(a, env, None, None, None, donor=False)
    original = fresh(art, b)
    restored = fresh(art.swapped(ids["swapped"]).swapped(ids["map"]), b)
    assert torch.equal(original, restored)
    losses = {name: grade(fresh(art.swapped(h), b)) for name, h in ids.items()}
    X, labels, on = b.bought()
    losses["no_operations"] = grade(BK.TB.solved(X, b.asked, labels, on, b.classes, 64))
    losses["top6_mixture"] = grade(BK.answers(art, b, s)[1])
    sharp = bench(g, R, i, "sharper")
    a, _, _ = B.go(sharp, fixed(), nodes=nodes)
    losses["sharper_frozen"] = grade(fresh(BK.Grafted(sharp.tables, sharp.slots, nodes, art.change), sharp))
    losses["sharper_rerank"] = grade(fresh(a, sharp))
    full = bench(g, R, i, "sharper")
    new_art, _, _ = B.go(full, fixed(), nodes=sharper_nodes)
    losses["sharper_all"] = grade(fresh(new_art, full))
    stats["changed_donor"] = (nodes != sharper_nodes).any(1)
    stats["sharper_edit"] = (a.change > 0) & (a.change <= 8 * b.T)
    return {k: v.cpu().numpy() for k, v in {**stats, **losses}.items()}


def summarize(records):
    """Intervals condition on the disclosed generator and resample paired donors."""
    n = len(records["map"])
    assert n % 2 == 0
    # Counterfactual rule: keep MAP unless the best edit beats BOTH non-edits
    # on evidence alone. The best within-edit candidate is unchanged by this.
    records = dict(records, evidence_override=np.where(
        records["prior_flip"], records["force_edit"], records["map"]))
    flags = [k for k, a in records.items() if a.dtype == np.bool_]
    losses = [k for k in records if k not in flags]
    assert all(x.shape == (n,) and np.isfinite(x).all() for x in records.values())
    keys = list(records)
    mean = lambda v: round(float(np.mean(v, dtype=np.float64)), 6)
    counts = {k: int(records[k].sum()) for k in flags}
    assert counts["edit"] + counts["keep"] + counts["raw"] == n
    assert counts["edit"] <= counts["pooled_edit"]
    non = ~records["edit"]
    assert np.array_equal(records["map"][non], records["told"][non])
    slices = {"all": np.ones(n, bool), "non_edit": non,
              "keep": records["keep"], "fallback": records["raw"],
              "edit": records["edit"], "prior_flip": records["prior_flip"]}
    metrics = {}
    for name, m in slices.items():
        if not m.any():
            continue
        metrics[name] = {"n": int(m.sum()),
                         "wins_if_forced": int((records["force_edit"][m] < records["map"][m]).sum()),
                         "losses_if_forced": int((records["force_edit"][m] > records["map"][m]).sum()),
                         "pooled_edits": int(records["pooled_edit"][m].sum()),
                         "loss": {k: mean(records[k][m]) for k in losses}}
    comparisons = [("swapped", "map"), ("map", "told"), ("map", "pooled"),
                   ("map", "top6_mixture"), ("map", "evidence_override"), ("map", "force_edit"),
                   ("force_edit", "force_node"), ("force_node", "force_identity"),
                   ("map", "force_identity"), ("map", "sharper_frozen"),
                   ("sharper_frozen", "sharper_rerank"), ("sharper_rerank", "sharper_all")]
    offsets = np.random.default_rng(2045).integers(n // 2, size=(10000, n // 2))
    contrasts = {}
    for a, b in comparisons:
        z = (records[a].astype(float) - records[b]).reshape(-1, 2).mean(1)
        ci = np.quantile(z[offsets].mean(1), [.025, .975])
        contrasts[a + " minus " + b] = [mean(z), *np.round(ci, 6).tolist()]
    return dict(note="Exploratory replay of disclosed tw0, six fixed lots. Outside log loss after recipient-only refit. "
                     "Force arms and sharper tables use simulator privileges. No tested generalization claim.",
                implementation="2857605f739fbfed6f2c920baf17ad8139981455",
                seed=71, donor_pairs=n // 2, exact_restoration=True,
                torch=str(torch.__version__), numpy=np.__version__,
                counts=counts, slices=metrics, donor_bootstrap_95=contrasts,
                columns=keys,
                # Two consecutive rows per donor. No question labels are exported.
                rows=[[int(records[k][i]) if k in flags else round(float(records[k][i]), 6)
                       for k in keys] for i in range(n)])


def combine(batches):
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=128)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.groups <= 0:
        parser.error("--groups must be positive")
    torch.set_num_threads(1)
    g, R, y = twins(groups=args.groups)
    plain = donor_pairs(g, R)
    fine = donor_pairs(g, R, "sharper")
    batches = [evaluate(g, R, y, i, plain[i], fine[i]) for i in torch.arange(len(R)).split(8)]
    result = summarize(combine(batches))
    raw = json.dumps(result, separators=(",", ":"), allow_nan=False)
    if args.out is None:
        print(raw)
    else:
        args.out.write_text(raw + "\n")


if __name__ == "__main__":
    main()
