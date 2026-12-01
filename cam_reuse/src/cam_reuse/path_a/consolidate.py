"""OEL consolidation (on-policy context distillation) of extracted experiential knowledge into a LoRA adapter.

Upstream (microsoft/LMOps oel @ 6f53ef41, ``ray_trainer.fit`` L1795-2010, ``dp_actor.update_policy``,
``core_algos.kl_penalty``), reproduced on a plain transformers + PEFT stack because the upstream verl fork cannot load
Ornith (transformers < 5.2):

1. take stored deployment contexts (the decision prompts the policy acted on, without any experience block);
2. the current student (Ornith + LoRA, no experience in context) samples a response on each (temperature 0.7,
   n = 1: on-policy);
3. the teacher is the frozen initial model (here: the same weights with the adapter disabled - upstream's
   ``ref_policy_wg``) with the experience injected into the same context (``oel.teacher_context``), scoring the
   student's response tokens;
4. loss = token-mean of ``kl_penalty(student_logp, teacher_logp, "full")`` over the student's top-k (256) vocabulary
   indices per response position, no renormalisation (``KL_RENORM_TOPK=False``) - the reverse KL of the student
   from the teacher; no reward, no advantage.

Changes from upstream (CAM_REUSE.md section 6): LoRA instead of full fine-tuning (lr 1e-6 upstream -> a LoRA-scale
lr), single GPU without FSDP / sequence packing, HF ``generate`` instead of vLLM for the student's samples.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from .oel import kl_penalty, teacher_context
from .ornith_policy import OrnithPolicy


def _response_logprobs(model, prompt_ids: List[int], resp_ids: List[int], device, **kw) -> torch.Tensor:
    """log-softmax over the vocabulary at every response position: [R, V] (float32)."""
    ids = torch.tensor([prompt_ids + resp_ids], device=device)
    R = len(resp_ids)
    out = model(input_ids=ids, logits_to_keep=R + 1, use_cache=False, **kw)
    logits = out.logits[0, :-1].float()            # positions predicting resp tokens 0..R-1
    return logits.log_softmax(-1)


def consolidate(policy: OrnithPolicy, records: Sequence[Dict[str, Any]], experience: str, tools, *, steps: int = 40,
                batch: int = 4, lr: float = 1e-4, topk: int = 256, temperature: float = 0.7,
                max_new_tokens: int = 160, seed: int = 0, log=print, kl_mode: str = "oel",
                replay: Optional[Sequence[Dict[str, Any]]] = None, replay_frac: float = 0.5,
                anchor: Optional[str] = None, anchor_beta: float = 1.0) -> List[Dict[str, float]]:
    """kl_mode "oel": upstream ``kl_penalty(..., "full")`` over the student's top-k, not renormalised (OEL's
    default KL_RENORM_TOPK=False). Its partial sum can be negative and its minimiser puts only 1/e of the teacher's
    probability on the teacher's tokens (the rest goes to unconstrained tail tokens): with a strong teacher and a
    high learning rate the student converges there (observed: KL -0.27 after 64 steps at lr 2e-4). kl_mode "tail":
    the same reverse KL over the top-k plus one tail bucket (SDPO's ``add_tail`` and ``compute_self_distillation_loss``
    with alpha = 1, vendored verbatim), a proper KL >= 0 minimised only when the top-k probabilities and the tail mass
    both match the teacher's.

    Retention options (CAM Reuse, research code): ``replay`` - earlier contexts (earlier blocks' decision contexts and
    practice contexts) sampled as a fixed share ``replay_frac`` of every batch (``records`` are then the current
    block's contexts); ``anchor`` - on the replayed contexts, an extra ``anchor_beta`` x reverse KL (same tail-bucket
    form) of the student from the previously accepted adapter (the PEFT adapter named ``anchor``, frozen; or
    ``"__base__"`` for the base model), scoring the student's own samples: learning-without-forgetting in function
    space, so the student moves toward the new teacher without leaving what the accepted adapter did on earlier
    contexts unless the teacher asks for it."""
    assert policy.peft, "consolidation trains a LoRA adapter"
    model, tok, dev = policy.model, policy.tok, policy.device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    hist = []
    ctx = teacher_context(experience)
    pooled = bool(replay) and replay_frac < 0                 # one uniform pool; replayed contexts only flagged
    pool = [(r, False) for r in records] + [(r, True) for r in (replay or [])]
    n_rep = int(round(batch * replay_frac)) if (replay and not pooled) else 0
    for step in range(steps):
        t0 = time.time()
        if pooled:
            picks = [pool[rng.randrange(len(pool))] for _ in range(batch)]
            recs, is_rep = [r for r, _ in picks], [f for _, f in picks]
        else:
            recs = [records[rng.randrange(len(records))] for _ in range(batch - n_rep)]
            recs += [replay[rng.randrange(len(replay))] for _ in range(n_rep)]
            is_rep = [False] * (batch - n_rep) + [True] * n_rep
        s_prompts = [policy.render(r["messages"], tools) for r in recs]
        t_msgs = []
        for r in recs:
            m = [dict(x) for x in r["messages"]]
            head = m[0]["content"]
            from cam_live.native_format import NATIVE_USER
            assert head.startswith(NATIVE_USER)
            m[0]["content"] = NATIVE_USER + ctx + "\n\n" + head[len(NATIVE_USER):]
            t_msgs.append(m)
        t_prompts = [policy.render(m, tools) for m in t_msgs]
        model.eval()
        gens = policy.generate(s_prompts, max_new_tokens=max_new_tokens, temperature=temperature,
                               seed=seed * 7919 + step, adapter=True, logprobs=False)  # on-policy samples
        a_lps = [None] * len(gens)
        if anchor:
            with torch.no_grad():                                   # previous accepted adapter on replayed contexts
                for i, (sp, g) in enumerate(zip(s_prompts, gens)):
                    if is_rep[i] and g.token_ids:
                        sp_ids = tok(sp, add_special_tokens=False).input_ids
                        a_lps[i] = _response_logprobs(model, sp_ids, g.token_ids, dev,
                                                      adapter_names=[anchor]).to(torch.bfloat16)
        model.train()
        opt.zero_grad()
        tot, n_tok, tot_a = 0.0, 0, 0.0
        for i, (sp, tp, g) in enumerate(zip(s_prompts, t_prompts, gens)):
            resp = g.token_ids
            if not resp:
                continue
            sp_ids = tok(sp, add_special_tokens=False).input_ids
            tp_ids = tok(tp, add_special_tokens=False).input_ids
            with torch.no_grad(), model.disable_adapter():
                t_lp_full = _response_logprobs(model, tp_ids, resp, dev)          # teacher: base + experience
            s_lp_full = _response_logprobs(model, sp_ids, resp, dev)              # student: LoRA, no experience
            idx = s_lp_full.detach().topk(topk, dim=-1).indices                   # student's top-k (dp_actor)
            s_lp = s_lp_full.gather(-1, idx)
            t_lp = t_lp_full.gather(-1, idx)
            if kl_mode == "tail":
                from types import SimpleNamespace
                from .sdpo import compute_self_distillation_loss
                cfg = SimpleNamespace(full_logit_distillation=True, distillation_topk=topk, distillation_add_tail=True,
                                      alpha=1.0, is_clip=None)
                tok_loss, _ = compute_self_distillation_loss(
                    None, None, torch.ones(1, len(resp), device=dev), cfg, student_topk_log_probs=s_lp.unsqueeze(0),
                    teacher_topk_log_probs=t_lp.unsqueeze(0), loss_agg_mode="token-mean")
                kl = tok_loss.expand(len(resp))                                       # token-mean, per token
            else:
                kl = kl_penalty(s_lp, t_lp, "full")                               # [R]
            loss = kl.sum() / (batch * max(1, len(resp)))                         # token-mean per sequence
            if a_lps[i] is not None:
                from types import SimpleNamespace
                from .sdpo import compute_self_distillation_loss
                cfg = SimpleNamespace(full_logit_distillation=True, distillation_topk=topk, distillation_add_tail=True,
                                      alpha=1.0, is_clip=None)
                a_lp = a_lps[i].float().gather(-1, idx)
                a_loss, _ = compute_self_distillation_loss(
                    None, None, torch.ones(1, len(resp), device=dev), cfg, student_topk_log_probs=s_lp.unsqueeze(0),
                    teacher_topk_log_probs=a_lp.unsqueeze(0), loss_agg_mode="token-mean")
                loss = loss + anchor_beta * a_loss / batch
                tot_a += float(a_loss.detach()) * len(resp)
                a_lps[i] = None
            loss.backward()
            tot += float(kl.detach().sum())
            n_tok += len(resp)
            del t_lp_full, s_lp_full
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        model.eval()
        h = {"step": step, "kl_token": tot / max(1, n_tok), "tokens": n_tok, "seconds": time.time() - t0,
             "anchor_kl_token": tot_a / max(1, n_tok), "replayed": int(sum(is_rep))}
        hist.append(h)
        log(f"[consolidate] step {step} kl/token {h['kl_token']:.4f} tokens {n_tok} {h['seconds']:.1f}s")
    return hist
