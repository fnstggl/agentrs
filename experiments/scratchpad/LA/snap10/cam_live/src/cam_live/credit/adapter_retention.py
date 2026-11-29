"""cam_live.credit.adapter_retention — retention for the semantic adapters (EU, adapter interference, 2026-11-29).

The slow adapter step trains LoRA and the latent bridge for representation and grounding losses (world model,
content, bridge grounding, ...). The same adapters sit in the generator that proposes candidates and scores the
backbone prior pi0 (``predict.candidates.action_prior_scores``), so every slow step also moves the generator's
distribution on prompts no loss ever looked at: negative transfer to other objectives and families (LA: attempt 4's
adapters move P(read) at decision 0 of a workshop agent from 0.98 to 0.83; measured in docs/EU.md section 7).

Mechanism (functional regularisation of the generator, Learning without Forgetting, Li & Hoiem 2017; the
experiential-core counterpart is ``credit.retention``):

* :class:`GeneratorContexts` — a bounded, family-balanced buffer of what the generator actually read: the prompt the
  prior was scored from, a few candidate continuations and the belief passed to the bridge. ``action_prior_scores``
  hands every scored prompt to the buffer the model carries (``model.generator_contexts``); the agent labels it
  with the current objective and family (``set_task``). Every ``held_every``-th context is held out: never trained
  on, it validates.
* reference: the BASE model's next-token distribution at every continuation position (LoRA B = 0, no bridge input:
  the pretrained generator), a pure function of (prompt, continuation) under the frozen backbone, computed once per
  context and kept as the reference's top-k token ids / log-probabilities (never persisted: recomputed on load).
* loss: mean over positions of KL(reference || current) between the distributions coarse-grained to the
  reference's top-k tokens plus one bucket for the rest (an exact KL of the partitions, a lower bound of the
  full-vocabulary KL), current = the adapters as the generator uses them (LoRA and, with the stored belief, the
  bridge). Its gradient joins the providers' in the slow step (conflict projection, update projection).
* gate: the same KL on held-out contexts of OTHER objectives / families than the step's batch, before and after the
  step; a step that raises it by more than ``tol`` or leaves it above ``budget`` (and higher than before) is undone
  exactly like a guard rejection (``ContinualLearner._slow_update``).
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

NAME = "adapter_retention"


@dataclass
class GenContext:
    cid: str
    prompt: str
    completions: List[str]
    latent: Optional[List[float]]
    family: str
    objective_id: str
    held_out: bool
    seq: int = 0
    #: per completion: (completion token ids [n], reference top-k ids [n, k], reference log-probs [n, k + 1]
    #: (last column: the rest bucket)); computed lazily, never persisted
    ref: Optional[List[Tuple[Tensor, Tensor, Tensor]]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {"cid": self.cid, "prompt": self.prompt, "completions": list(self.completions),
                "latent": None if self.latent is None else [round(float(x), 6) for x in self.latent],
                "family": self.family, "objective_id": self.objective_id, "held_out": bool(self.held_out),
                "seq": int(self.seq)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GenContext":
        return cls(cid=d["cid"], prompt=d["prompt"], completions=list(d["completions"]), latent=d.get("latent"),
                   family=d.get("family", ""), objective_id=d.get("objective_id", ""),
                   held_out=bool(d.get("held_out")), seq=int(d.get("seq", 0)))


@contextlib.contextmanager
def base_generator(bb: Any) -> Iterator[None]:
    """The backbone with every LoRA B at zero (an exact no-op: the pretrained generator); restored afterwards.
    Callers pass no bridge input, so the bridge is not used either."""
    Bs = [m.lora_B for m in getattr(bb, "lora_modules", [])]
    saved = [b.detach().clone() for b in Bs]
    try:
        with torch.no_grad():
            for b in Bs:
                b.zero_()
        yield
    finally:
        with torch.no_grad():
            for b, s in zip(Bs, saved):
                b.copy_(s)
        if hasattr(bb, "mark_adapters_updated"):
            bb.mark_adapters_updated()


def continuation_logits(bb: Any, prompt: str, comp_ids: Sequence[int], latent: Optional[Tensor]) -> Tensor:
    """[n, V] float32 logits of the backbone at the positions that predict ``comp_ids`` after ``prompt`` (prompt
    tokenised and truncated exactly as the prior scorer does; with ``latent`` read through the bridge).
    Differentiable w.r.t. the adapters when gradients are enabled."""
    P = bb._prompt_ids(prompt)
    ids, attn = bb._pad([list(P) + list(comp_ids)])
    mem = None if latent is None else bb.bridge.memory(latent.to(bb.device))
    with bb._bridged(mem):
        h = bb._hidden(ids, attn)
    pos = torch.arange(len(P) - 1, len(P) - 1 + len(comp_ids), device=h.device)
    return bb._logits(h[0, pos]).to(torch.float32)


def coarse_logprobs(logits: Tensor, top: Tensor) -> Tensor:
    """[n, k + 1]: log-probabilities of the tokens ``top`` [n, k] and of the rest of the vocabulary (exact:
    logsumexp of the complement)."""
    lse = torch.logsumexp(logits, -1, keepdim=True)
    sel = logits.gather(1, top) - lse
    rest_logits = logits.scatter(1, top, float("-inf"))
    rest = torch.logsumexp(rest_logits, -1, keepdim=True) - lse
    return torch.cat([sel, rest], 1)


def coarse_kl(ref: Tensor, cur: Tensor) -> Tensor:
    """[n] KL(ref || cur) of two coarse-grained distributions given as log-probabilities [n, k + 1]."""
    p = ref.exp()
    return (p * (ref - cur)).sum(-1).clamp_min(0.0)


class GeneratorContexts:
    """Buffer of generator contexts (see the module docstring)."""

    def __init__(self, *, capacity: int = 64, held_every: int = 3, completions: int = 2, max_tokens: int = 48,
                 top_k: int = 32, seed: int = 0):
        self.capacity, self.held_every = int(capacity), max(2, int(held_every))
        self.n_completions, self.max_tokens, self.top_k = int(completions), int(max_tokens), int(top_k)
        self.items: List[GenContext] = []
        self.task: Tuple[str, str] = ("", "")
        self.n_seen = 0
        self.rng = random.Random(7_100_003 + int(seed))
        self.stats = {"observed": 0, "duplicates": 0, "dropped": 0, "references": 0}

    # ---- filling ----------------------------------------------------------------------------------------------------
    def set_task(self, objective_id: str, family: str = "") -> None:
        self.task = (str(objective_id or ""), str(family or ""))

    def observe(self, prompt: str, pieces: Sequence[Tuple[str, str, str]], latent: Optional[Tensor] = None,
                scores: Optional[Sequence[float]] = None) -> Optional[GenContext]:
        """Keep one scored prompt: the candidate the prior ranked highest and further ones drawn at random."""
        if not prompt or not pieces:
            return None
        self.stats["observed"] += 1
        comps = ["".join(p) for p in pieces]
        order = list(range(len(comps)))
        if scores is not None and len(scores) == len(comps):
            best = max(order, key=lambda i: float(scores[i]))
            rest = [i for i in order if i != best]
            self.rng.shuffle(rest)
            order = [best] + rest
        else:
            self.rng.shuffle(order)
        chosen = [comps[i] for i in order[:max(1, self.n_completions)]]
        cid = hashlib.sha256(("\x00".join([prompt] + chosen)).encode("utf-8", "surrogatepass")).hexdigest()[:24]
        if any(c.cid == cid for c in self.items):
            self.stats["duplicates"] += 1
            return None
        held = (self.n_seen % self.held_every) == self.held_every - 1
        self.n_seen += 1
        lat = None if latent is None else [float(x) for x in latent.detach().reshape(-1).float().cpu().tolist()]
        c = GenContext(cid=cid, prompt=prompt, completions=chosen, latent=lat, family=self.task[1],
                       objective_id=self.task[0], held_out=held, seq=self.n_seen)
        self.items.append(c)
        self._shrink()
        return c

    def _shrink(self) -> None:
        """Over capacity: drop the oldest context of the most numerous family (family-balanced retention), from
        whichever of its splits is above its share (1 / held_every held out)."""
        while len(self.items) > self.capacity:
            fams: Dict[str, List[GenContext]] = {}
            for c in self.items:
                fams.setdefault(c.family or c.objective_id, []).append(c)
            big = max(fams.values(), key=lambda g: (len(g), -min(x.seq for x in g)))
            held = [c for c in big if c.held_out]
            train = [c for c in big if not c.held_out]
            pool = held if (held and (not train or len(held) * (self.held_every - 1) > len(train))) else train
            self.items.remove(min(pool, key=lambda x: x.seq))
            self.stats["dropped"] += 1

    # ---- selection --------------------------------------------------------------------------------------------------
    def train_items(self, n: int) -> List[GenContext]:
        pool = [c for c in self.items if not c.held_out]
        if not pool or n <= 0:
            return []
        fams: Dict[str, List[GenContext]] = {}
        for c in pool:
            fams.setdefault(c.family or c.objective_id, []).append(c)
        out: List[GenContext] = []
        keys = sorted(fams)
        self.rng.shuffle(keys)
        while len(out) < min(n, len(pool)):          # one per family in turn, at random within a family
            for k in keys:
                left = [c for c in fams[k] if c not in out]
                if left and len(out) < n:
                    out.append(self.rng.choice(left))
        return out

    def val_items(self, n: int, exclude: Sequence[str] = ()) -> List[GenContext]:
        """Held-out contexts, preferring families / objectives not in ``exclude`` (the step's own); deterministic
        (the same set before and after a step)."""
        held = [c for c in self.items if c.held_out]
        ex = set(exclude)
        other = [c for c in held if (c.family or c.objective_id) not in ex and c.objective_id not in ex]
        use = other if other else held
        return sorted(use, key=lambda c: c.cid)[:max(0, n)]

    # ---- reference and loss ---------------------------------------------------------------------------------------
    def _latent(self, c: GenContext, bb: Any) -> Optional[Tensor]:
        if c.latent is None:
            return None
        return torch.tensor(c.latent, dtype=torch.float32, device=bb.device).reshape(1, -1)

    def ensure_reference(self, model: Any, items: Sequence[GenContext]) -> None:
        bb = model.backbone
        todo = [c for c in items if c.ref is None]
        if not todo:
            return
        with base_generator(bb), torch.no_grad():
            for c in todo:
                refs = []
                for comp in c.completions:
                    ids = (bb._encode(comp) if comp else [])[:self.max_tokens]
                    if not ids:
                        continue
                    lg = continuation_logits(bb, c.prompt, ids, None)
                    k = min(self.top_k, lg.shape[-1] - 1)
                    top = lg.topk(k, -1).indices
                    refs.append((torch.tensor(ids, dtype=torch.long), top.cpu(), coarse_logprobs(lg, top).cpu()))
                c.ref = refs
                self.stats["references"] += 1

    def kl(self, model: Any, items: Sequence[GenContext], *, grad: bool) -> Tuple[Optional[Tensor], int]:
        """Mean per-position KL(base || current) over ``items`` (None without positions) and the position count."""
        if not items:
            return None, 0
        self.ensure_reference(model, items)
        bb = model.backbone
        tot: Optional[Tensor] = None
        n = 0
        ctx = contextlib.nullcontext() if grad else torch.no_grad()
        with ctx:
            for c in items:
                lat = self._latent(c, bb)
                for ids, top, ref in c.ref or []:
                    lg = continuation_logits(bb, c.prompt, ids.tolist(), lat)
                    cur = coarse_logprobs(lg, top.to(lg.device))
                    s = coarse_kl(ref.to(lg.device), cur).sum()
                    tot = s if tot is None else tot + s
                    n += int(ids.numel())
        if tot is None or n == 0:
            return None, 0
        return tot / n, n

    # ---- state ------------------------------------------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {"items": [c.to_dict() for c in self.items], "n_seen": self.n_seen, "task": list(self.task),
                "stats": dict(self.stats)}

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        self.items = [GenContext.from_dict(d) for d in st.get("items", [])]
        self.n_seen = int(st.get("n_seen", len(self.items)))
        t = st.get("task") or ["", ""]
        self.task = (str(t[0]), str(t[1]))
        self.stats.update(st.get("stats", {}))

    def summary(self) -> Dict[str, Any]:
        fams: Dict[str, int] = {}
        for c in self.items:
            fams[c.family or c.objective_id] = fams.get(c.family or c.objective_id, 0) + 1
        return {"n": len(self.items), "held_out": sum(1 for c in self.items if c.held_out), "families": fams,
                **self.stats}


def finite(x: Optional[float]) -> bool:
    return x is not None and math.isfinite(float(x))
