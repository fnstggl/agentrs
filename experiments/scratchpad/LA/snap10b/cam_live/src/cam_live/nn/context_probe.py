"""cam_live.nn.context_probe — can the experiential core / predictor use an OLDER context item? (PS, for amendment
items 3 and 5; G3-act's finding that real beliefs are ~insensitive to older items, docs/ST.md §6.2.)

A separating test through the real prediction path — tokenizer → experiential core → decision trunk → feature map →
world-model heads (``predict.heads.world_batch`` / ``predict.world.world_nll``, the agent's world-model loss without
bootstrap weights) — on a loss that can only fall by using an older item:

* context = goal item, a **cue** item ``lag`` positions before the newest, and distractor items (other metrics, other
  texts, random values) everywhere else, ``n_items`` in total; the cue is a quantity ``cue.reading = c`` (value
  channel) and / or a text naming one of ``n_codes`` codes (semantic channel);
* target: one real-valued outcome ``result.value = scale * c + noise`` of the executed action (the same action every
  time), so neither the action, the goal nor the newest item says anything about it;
* the best cue-free prediction has the target's marginal NLL; anything below it requires the older item.

Measured: held-out NLL before / during training against the cue-free optimum, the relative change of the belief when
only the cue changes (G3-act's sensitivity metric), the gradient reaching the cue's token against the newest token's,
and the attention mass the newest position puts on the cue.

    python -m cam_live.nn.context_probe --scale debug --lags 1,8,32 --steps 400 --lr 3e-4,3e-3 --out R.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..contracts import ActionSpec, ExperienceItem, ItemKind, OutcomeKind, OutcomeObservation, OutcomeQuery, Quantity

WORDS = ("amber", "basil", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "jasper", "kelp",
         "lumen", "mosaic", "nectar", "onyx", "prism", "quartz", "russet", "sable", "tundra")


def make_sample(rng: random.Random, n_items: int, lag: int, *, channel: str = "value", n_codes: int = 4,
                t0: float = 1.0e9, scale: float = 2.0, noise: float = 0.1) -> Tuple[List[ExperienceItem], float, float]:
    """(context items oldest first, target y, cue value c). ``lag`` = 1 puts the cue in the newest position."""
    n_items = max(n_items, lag + 1)
    if channel == "text":
        k = rng.randrange(n_codes)
        c = (k - (n_codes - 1) / 2.0) / max(1.0, (n_codes - 1) / 2.0)
        cue_text, cue_q = f"the calibration code is {WORDS[k]}", []
    else:
        c = rng.gauss(0.0, 1.0)
        cue_text, cue_q = "calibration reading", [Quantity("cue.reading", c)]
    items = [ExperienceItem(kind=ItemKind.GOAL, text="predict the result of the measurement", ts=t0, ref="goal")]
    pos_cue = n_items - lag                   # index among items[1:]
    for i in range(1, n_items):
        ts = t0 + 60.0 * i
        if i == pos_cue:
            items.append(ExperienceItem(kind=ItemKind.OBSERVATION, text=cue_text, ts=ts, ref=f"i{i}", quantities=cue_q))
        else:
            w = rng.choice(WORDS)
            items.append(ExperienceItem(kind=rng.choice((ItemKind.OBSERVATION, ItemKind.EVENT)),
                                        text=f"{w} {rng.choice(WORDS)} status", ts=ts, ref=f"i{i}",
                                        quantities=[Quantity(f"noise.{w}", rng.gauss(0.0, 1.0))]))
    if lag == n_items:                        # cue in the goal slot is not allowed: lag counts non-goal items
        raise ValueError("lag must be < n_items")
    y = scale * c + rng.gauss(0.0, noise)
    return items, y, c


ACTION = ActionSpec("probe-act", "lab.act", arguments={"channel": 0}, modality="api")
QUERY = OutcomeQuery("probe-q", "result.value", kind=OutcomeKind.REAL, horizon_s=3600.0,
                     description="the measured result after the action")


def _forward(model: Any, heads: Any, contexts: Sequence[Sequence[ExperienceItem]], ys: Sequence[float],
             update_scaler: bool) -> Tuple[torch.Tensor, Any, Any]:
    from ..predict.heads import world_batch
    from ..predict.world import world_nll
    tok = model.tokenize([list(c) for c in contexts])
    out = model.core_forward(tok, None)
    e_a, _ = model.encode_actions([[ACTION]] * len(contexts))
    e_g = model.encode_goals(["predict the result of the measurement"] * len(contexts))
    z = model.decision_latent(out.b, e_a, e_g)[:, 0]
    rows = [[(QUERY, OutcomeObservation(query_id=QUERY.query_id, status="observed", value=float(y),
                                         observed_at=1.0e9 + 1e6))] for y in ys]
    wb = world_batch(model, heads, z, rows, update_scaler=update_scaler)
    loss, _ = world_nll(wb.out, wb.targets, q_mask=wb.q_mask, normaliser=heads.normaliser)
    return loss, out, tok


def marginal_nll(ys: Sequence[float]) -> float:
    """NLL of the best cue-free Gaussian (the targets' own mean and variance) — the floor without the cue."""
    m = sum(ys) / len(ys)
    v = sum((y - m) ** 2 for y in ys) / len(ys)
    return 0.5 * math.log(2 * math.pi * v) + 0.5


@torch.no_grad()
def eval_nll(model: Any, heads: Any, data: Sequence[Tuple[List[ExperienceItem], float, float]], bs: int = 32) -> float:
    """Mean per-target NLL of the world model's ensemble predictive (``record_world_nll``'s quantity) on ``data``."""
    from ..predict import dists as D
    from ..predict.heads import world_batch
    tot, n = 0.0, 0
    for i in range(0, len(data), bs):
        chunk = data[i:i + bs]
        tok = model.tokenize([c for c, _, _ in chunk])
        b = model.core_forward(tok, None).b
        e_a, _ = model.encode_actions([[ACTION]] * len(chunk))
        z = model.decision_latent(b, e_a, model.encode_goals(["predict the result of the measurement"] * len(chunk)))[:, 0]
        rows = [[(QUERY, OutcomeObservation(query_id=QUERY.query_id, status="observed", value=float(y),
                                             observed_at=1.0e9 + 1e6))] for _, y, _ in chunk]
        wb = world_batch(model, heads, z, rows, update_scaler=False)
        mask = wb.mask()
        y = D.safe_targets(wb.targets.y.to(wb.out.raw.dtype), mask)
        lp = wb.out.log_prob(y, event=wb.targets.observed)[:, :, 0]          # [M, B, Q], standardised units
        # back to the target's own units (the world head scores (y - loc) / scale: add the Jacobian log scale),
        # so the number is comparable with the cue-free floor ``marginal_nll``
        tot += float(((-lp).mean(0) + torch.log(wb.real_scale.to(lp.dtype))).sum())
        n += len(chunk)
    return tot / max(1, n)


CANDIDATES = [ActionSpec(f"probe-c{i}", op, arguments=args, modality="api") for i, (op, args) in enumerate(
    [("lab.act", {"channel": 0}), ("lab.act", {"channel": 1}), ("lab.probe", {"channel": 0}),
     ("lab.probe", {"channel": 1}), ("lab.unlock", {}), ("internal.wait", {"seconds": 600})])]


@torch.no_grad()
def _policy(model: Any, heads: Any, items: Sequence[ExperienceItem]) -> torch.Tensor:
    b = model.core_forward(model.tokenize([list(items)]), None).b
    e_a, _ = model.encode_actions([CANDIDATES])
    z = model.decision_latent(b, e_a, model.encode_goals(["predict the result of the measurement"]))
    mask = torch.ones(1, len(CANDIDATES), dtype=torch.bool, device=z.device)
    return heads.policy(z, mask, b).probs[0].double().cpu()


def sensitivity(model: Any, rng: random.Random, n_items: int, lag: int, channel: str, n: int = 16,
                heads: Any = None) -> Dict[str, float]:
    """Relative change of b when only the cue changes; total variation of the (untrained-for-this-task) policy head's
    distribution over a fixed candidate set when only the cue changes; gradient norm of a b-projection w.r.t. the cue
    token vs the newest token; attention mass of the newest position on the cue (mean over layers and heads)."""
    rel, gr, att, tv = [], [], [], []
    core = model.exp.core
    proj = torch.randn(model.d_model, generator=torch.Generator().manual_seed(7))
    for _ in range(n):
        items, _, c = make_sample(rng, n_items, lag, channel=channel)
        items2 = list(items)
        j = len(items) - lag
        cue = items[j]
        alt = ExperienceItem(kind=cue.kind, text=cue.text if channel == "value" else
                             f"the calibration code is {WORDS[(WORDS.index(cue.text.split()[-1]) + 1) % 4]}",
                             ts=cue.ts, ref=cue.ref, quantities=[Quantity("cue.reading", -c - 1.0)] if channel == "value" else [])
        items2[j] = alt
        with torch.no_grad():
            b1 = model.core_forward(model.tokenize([items]), None).b
            b2 = model.core_forward(model.tokenize([items2]), None).b
        rel.append(float((b1 - b2).norm() / b1.norm()))
        if heads is not None:
            tv.append(float(0.5 * (_policy(model, heads, items) - _policy(model, heads, items2)).abs().sum()))
        tok = model.tokenize([items])
        x = tok.x.detach().clone().requires_grad_(True)
        tok.x = x
        out = model.core_forward(tok, None)
        (out.b[0] @ proj.to(out.b.device)).backward()
        g = x.grad[0].norm(dim=-1)
        gr.append(float(g[j] / g[len(items) - 1].clamp_min(1e-12)))
        att.append(_attention_on(core, tok, j))
    med = lambda v: sorted(v)[len(v) // 2]                                   # noqa: E731
    return {"rel_belief_change_median": med(rel), "grad_cue_over_newest_median": med(gr),
            "attention_on_cue_mean": sum(att) / len(att), "uniform_attention": 1.0 / n_items,
            "policy_tv_median": med(tv) if tv else None}


@torch.no_grad()
def _attention_on(core: Any, tok: Any, j: int) -> float:
    """Mean attention weight of the newest position on position j over all blocks and heads (recomputed exactly as
    ``CausalSelfAttention.forward`` does)."""
    from .core import apply_rotary, elapsed_features, rotary_tables
    x, pad = tok.x, tok.pad_mask
    B, T, D = x.shape
    dev = x.device
    state = core.init_state(B, dev)
    time_ = tok.time.to(torch.float64)
    ar = torch.arange(T, device=dev)
    causal = ar[None, :] <= ar[:, None]
    allowed = causal[None] & (pad[:, None, :] | torch.eye(T, dtype=torch.bool, device=dev)[None])
    neg = torch.zeros(B, 1, T, T, device=dev, dtype=x.dtype).masked_fill(~allowed[:, None], float("-inf"))
    tfeat = elapsed_features(time_[:, :, None] - time_[:, None, :])
    rot = rotary_tables(T, D // core.n_heads, dev)
    # slots as the core reads them for a fresh state
    fresh = torch.ones(B, dtype=torch.bool, device=dev)
    cond = core.elapsed_proj(elapsed_features(torch.zeros(B, dtype=torch.float64, device=dev))) + core.fresh_emb
    slots_read = core.slot_read_norm(state.slots) + cond.unsqueeze(1)
    h = x
    ws = []
    last = int(pad[0].sum()) - 1
    for blk in core.blocks:
        a = blk.attn
        hn = blk.n1(h)
        q, k, v = a.qkv(hn).view(B, T, 3, a.h, D // a.h).permute(2, 0, 3, 1, 4)
        q, k = apply_rotary(q, *rot), apply_rotary(k, *rot)
        bias = neg + a.time_bias(tfeat).permute(0, 3, 1, 2)
        w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + bias, -1)    # [B, H, T, T]
        ws.append(float(w[0, :, last, j].mean()))
        h = blk(h, neg, tfeat, rot, slots_read)
    return sum(ws) / len(ws)


class ContextReadout(torch.nn.Module):
    """PROTOTYPE (probe only): content-addressed retrieval of individual context items into the belief.
    Per head, a query from the newest position's stream state attends over every item's own token embedding with
    QK-normalised logits (learned temperature), the pooled value is RMS-normalised and added to ``b`` through a
    per-dimension gate (``gate_init`` 0: an exact no-op)."""

    def __init__(self, d: int, n_heads: int = 4, d_head: int = 64, scale_init: float = 5.0, gate_init: float = 0.0):
        super().__init__()
        from .core import RMSNorm
        self.h, self.dh = n_heads, d_head
        self.nq, self.nk = RMSNorm(d), RMSNorm(d)
        self.q = torch.nn.Linear(d, n_heads * d_head, bias=False)
        self.k = torch.nn.Linear(d, n_heads * d_head, bias=False)
        self.v = torch.nn.Linear(d, n_heads * d_head, bias=False)
        self.o = torch.nn.Linear(n_heads * d_head, d, bias=False)
        self.no = RMSNorm(d, affine=False)
        for lin in (self.q, self.k, self.v, self.o):
            torch.nn.init.normal_(lin.weight, std=1.0 / math.sqrt(lin.in_features))
        self.log_scale = torch.nn.Parameter(torch.full((n_heads,), math.log(scale_init)))
        self.gate = torch.nn.Parameter(torch.full((d,), float(gate_init)))

    def forward(self, h_last: torch.Tensor, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q(self.nq(h_last)).view(B, self.h, 1, self.dh)
        k = self.k(self.nk(x)).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.v(self.nk(x)).view(B, T, self.h, self.dh).transpose(1, 2)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6)
        logits = (q @ k.transpose(-1, -2)) / self.dh * self.log_scale.exp().view(1, -1, 1, 1)
        logits = logits.masked_fill(~pad[:, None, None, :], float("-inf"))
        r = (torch.softmax(logits, -1) @ v).transpose(1, 2).reshape(B, self.h * self.dh)
        return self.gate * self.no(self.o(r))


def attach_readout(model: Any, gate_init: float = 0.0, n_heads: int = 4) -> ContextReadout:
    """Probe-only: add a ContextReadout to the experiential group and to the core's belief (b + readout)."""
    core = model.exp.core
    ro = ContextReadout(model.d_model, n_heads=n_heads, gate_init=gate_init).to(core.slot_init.device)
    model.exp.add_module("ctx_readout_probe", ro)
    orig = core.forward

    def forward(tokens: Any, state: Any = None) -> Any:
        out = orig(tokens, state)
        rows = torch.arange(out.h.shape[0], device=out.h.device)
        last = out.aux["last_index"]
        out.b = out.b + ro(out.h[rows, last], tokens.x, tokens.pad_mask)
        return out
    core.forward = forward
    return ro


#: KEY=VALUE configuration overrides of scale "real" (``--set``; eval.oe_runner.apply_overrides)
OVERRIDES: List[str] = []


def build(scale: str, seed: int, max_context: int = 0) -> Tuple[Any, Any]:
    """``scale`` = "debug" | a preset (tiny random backbone, CPU) | "real" (the default configuration: Qwen3-4B + 50m
    core on the GPU; call inside the shared GPU lock)."""
    from ..config import CamLiveConfig
    from ..nn.model import build_model
    from ..predict.heads import attach_heads
    if scale == "real":
        cfg = CamLiveConfig.load()
        cfg.device = "cuda"
        if OVERRIDES:                              # BB: e.g. the qwen3_5 backbone (backbone.loader=qwen3_5, ...)
            from ..eval.oe_runner import apply_overrides
            apply_overrides(cfg, OVERRIDES)
    else:
        cfg = CamLiveConfig.debug()
        cfg.backbone.tiny_vocab = 4096
    if scale not in ("debug", "real"):
        import dataclasses
        mc = cfg.core.max_context
        cfg.core = dataclasses.replace(cfg.core.apply_scale(scale), max_context=mc)
    if max_context and max_context > cfg.core.max_context:
        cfg.core.max_context = int(max_context)
    cfg.seed = seed
    torch.manual_seed(seed)
    model = build_model(cfg)
    return model, attach_heads(model)


def run(scale: str, seed: int, lag: int, n_items: int, steps: int, lr: float, channel: str, batch: int = 16,
        eval_every: int = 50, n_eval: int = 128, readout: str = "", freeze: str = "",
        core_lr_scale: float = 1.0, exp_lr_scale: float = 1.0, train_semantic_projection: bool = False
        ) -> Dict[str, Any]:
    from .api import GROUP_EXPERIENTIAL, GROUP_HEADS
    model, heads = build(scale, seed, max_context=max(n_items, 0) if n_items > 48 else 0)
    model.exp.tokenizer.freeze_semantic_projection = not train_semantic_projection
    if readout:                                   # "gate=<g>" (probe prototype)
        attach_readout(model, gate_init=float(readout.split("=")[1]))
    if n_items > model.core_cfg.max_context:
        raise ValueError(f"n_items {n_items} > max_context {model.core_cfg.max_context}")
    rng = random.Random(1000 + seed)
    test = [make_sample(random.Random(10_000 + i), n_items, lag, channel=channel) for i in range(n_eval)]
    floor = marginal_nll([y for _, y, _ in test])
    frozen = []
    for prefix in [f for f in freeze.split(",") if f]:           # intervention: parameters (by name prefix) not trained
        for n, p in model.named_parameters():
            if n.startswith(prefix):
                p.requires_grad_(False)
                frozen.append(n)
    groups = model.param_groups()
    params = [p for g in (GROUP_EXPERIENTIAL, GROUP_HEADS) for p in groups[g] if p.requires_grad]
    core_ids = {id(p) for p in model.exp.core.parameters()}
    exp_ids = {id(p) for p in model.exp.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in params if id(p) not in exp_ids], "lr": lr},           # heads
                             {"params": [p for p in params if id(p) in exp_ids and id(p) not in core_ids],
                              "lr": lr * exp_lr_scale},
                             {"params": [p for p in params if id(p) in core_ids],
                              "lr": lr * exp_lr_scale * core_lr_scale}], weight_decay=0.0)
    sens0 = sensitivity(model, random.Random(5), n_items, lag, channel, n=8, heads=heads)
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps + 1):
        if step % eval_every == 0:
            model.eval()
            curve.append((step, eval_nll(model, heads, test)))
            model.train()
        if step == steps:
            break
        data = [make_sample(rng, n_items, lag, channel=channel) for _ in range(batch)]
        loss, _, _ = _forward(model, heads, [c for c, _, _ in data], [y for _, y, _ in data], update_scaler=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    model.eval()
    sens1 = sensitivity(model, random.Random(5), n_items, lag, channel, n=8, heads=heads)
    best = min(v for _, v in curve)
    return {"scale": scale, "seed": seed, "lag": lag, "n_items": n_items, "steps": steps, "lr": lr,
            "channel": channel, "batch": batch, "cue_free_floor_nll": floor, "nll_curve": curve,
            "final_nll": curve[-1][1], "best_nll": best, "uses_cue": curve[-1][1] < floor - 0.1,
            "sensitivity_before": sens0, "sensitivity_after": sens1, "seconds": time.time() - t0,
            "max_context": model.core_cfg.max_context, "d_model": model.d_model, "readout": readout,
            "frozen": frozen, "core_lr_scale": core_lr_scale, "exp_lr_scale": exp_lr_scale,
            "semantic_projection_frozen": bool(model.exp.tokenizer.freeze_semantic_projection)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cam_live.nn.context_probe")
    ap.add_argument("--scale", default="debug", help="debug | 5m | 20m | 50m (tiny CPU backbone) | real (GPU)")
    ap.add_argument("--lags", default="1,8,32")
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", default="3e-4,3e-3")
    ap.add_argument("--channel", default="value", help="value | text")
    ap.add_argument("--time-limit-s", type=float, default=0.0, help="stop starting new runs after this many seconds")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu-lock", action="store_true", help="hold the shared GPU lock for the whole run (scale real)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="configuration override of scale real (e.g. another backbone), recorded")
    ap.add_argument("--readout", default="", help="probe prototype: '' | 'gate=0' | 'gate=0.1' ...")
    ap.add_argument("--core-lr-scale", type=float, default=1.0, help="intervention: learning-rate multiplier of the "
                                                                       "experiential core's parameters")
    ap.add_argument("--exp-lr-scale", type=float, default=1.0, help="intervention: learning-rate multiplier of the "
                                                                      "whole experiential group (heads keep --lr)")
    ap.add_argument("--train-semantic-projection", action="store_true", help="the pre-PS behaviour")
    ap.add_argument("--freeze", default="", help="intervention: comma-separated parameter-name prefixes not trained, "
                                                  "e.g. exp.tokenizer.sem_proj")
    a = ap.parse_args(list(argv) if argv is not None else None)
    OVERRIDES[:] = list(a.set)
    torch.set_num_threads(a.threads)
    import contextlib
    lock = contextlib.nullcontext()
    if a.gpu_lock:
        from .gpu import gpu_lock
        lock = gpu_lock(timeout_s=4 * 3600.0, min_free_gb=12.0)
    with lock:
        return _main(a)


def _main(a: Any) -> int:
    res = []
    t_start = time.time()
    for seed in [int(s) for s in a.seeds.split(",")]:
        for lr in [float(x) for x in a.lr.split(",")]:
            for lag in [int(x) for x in a.lags.split(",")]:
                if a.time_limit_s and time.time() - t_start > a.time_limit_s:
                    print(json.dumps({"skipped": {"seed": seed, "lr": lr, "lag": lag}}), flush=True)
                    continue
                r = run(a.scale, seed, lag, a.n_items, a.steps, lr, a.channel, readout=a.readout, freeze=a.freeze,
                        core_lr_scale=a.core_lr_scale, exp_lr_scale=a.exp_lr_scale,
                        train_semantic_projection=a.train_semantic_projection)
                res.append(r)
                print(json.dumps({k: r[k] for k in ("scale", "seed", "lr", "lag", "channel", "readout", "cue_free_floor_nll",
                                                    "final_nll", "best_nll", "seconds")}
                                 | {"rel_b_before": r["sensitivity_before"]["rel_belief_change_median"],
                                    "rel_b_after": r["sensitivity_after"]["rel_belief_change_median"]}), flush=True)
                os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
                json.dump({"args": vars(a), "results": res}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
