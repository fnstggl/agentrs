"""SDPO (lasgroup/SDPO @ 7c457fc1, Apache-2.0; arXiv 2601.20802): feedback-conditioned self-distillation, on the
same plain transformers + PEFT trainer as OEL consolidation. Loaded verbatim from the vendored sources by AST:
``compute_self_distillation_loss`` and ``agg_loss`` (core_algos.py:1085 / 1027) and the reprompt / solution /
feedback templates (workers/config/actor.py ``SelfDistillationConfig`` defaults).

On-policy adaptation to multi-turn agents (CAM Reuse; ServiceLab is resettable): for a stored decision context the
current student samples n sibling actions; each sampled action is executed in a reconstructed copy of that decision's
environment state, so its *real* environment response is the feedback; a sibling whose action produced an
independently verified outcome (a component health check passed, or the objective's acceptance reading rose) is a
"successful attempt" (SDPO: reward >= success_reward_threshold). The teacher is the same model (current adapter, no
gradient) with the solution and / or the feedback appended to the last user turn (SDPO's reprompt template), scoring
the student's own tokens; loss = SDPO's generalised JSD (alpha 0.5) over the student's top-100 tokens plus the tail
bucket, token-mean. In open-world environments counterfactual execution is not available: there only the executed
action's feedback exists (the off-policy case SDPO does not cover).
"""
from __future__ import annotations

import ast
import copy
import random
import textwrap
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F

import cam_reuse

from ..envs.servicelab import ServiceLabTask
from .ornith_policy import OrnithPolicy, parse_call

_SRC = cam_reuse.THIRD_PARTY / "sdpo"


def _fn(path, name, glb):
    text = path.read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns: dict = {}
            exec(textwrap.dedent(ast.get_source_segment(text, node)), glb, ns)
            return ns[name]
    raise KeyError(name)


def _defaults(path, cls):
    text = path.read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            out = {}
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    try:
                        out[st.target.id] = ast.literal_eval(st.value)
                    except ValueError:
                        pass
            return out
    raise KeyError(cls)


def _masked_sum(values, mask, axis=None):
    return (values * mask).sum() if axis is None else (values * mask).sum(axis)


from typing import Any as _Any, Optional as _Optional  # noqa: E402

_G = {"torch": torch, "F": F, "Any": _Any, "Optional": _Optional,
      "verl_F": SimpleNamespace(masked_sum=_masked_sum, masked_mean=lambda v, m, axis=None: _masked_sum(v, m, axis) /
                                m.sum().clamp(min=1))}
agg_loss = _fn(_SRC / "core_algos.py.orig", "agg_loss", _G)
_G["agg_loss"] = agg_loss
compute_self_distillation_loss = _fn(_SRC / "core_algos.py.orig", "compute_self_distillation_loss", _G)
TEMPLATES = _defaults(_SRC / "actor_config.py.orig", "SelfDistillationConfig")
SD_CFG = SimpleNamespace(full_logit_distillation=True, distillation_topk=100, distillation_add_tail=True, alpha=0.5,
                         is_clip=None)          # sdpo.yaml / actor.yaml; is_clip needs off-policy steps (none here)


def rebuild(rec: Dict[str, Any], budget: int = 20) -> ServiceLabTask:
    """The environment state a stored decision was made in (replaying the executed calls of its context)."""
    task = ServiceLabTask(int(rec["world"]), rec["feature"], budget=budget)
    cands = task.candidates()
    for m in rec["messages"]:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            call = m["tool_calls"][0]["function"]
            idx, why = task.match(call)
            if idx is None:
                task.step_invalid(why)
            else:
                task.step(cands[idx])
    return task


def outcome(task: ServiceLabTask, text: str):
    t = copy.deepcopy(task)
    call = parse_call(text)
    idx, why = t.match(call)
    if idx is None:
        r = t.step_invalid(why)
    else:
        r = t.step(t.candidates()[idx])
    success = bool(r.verified) or r.reward > 0
    failed = r.status == "failed"
    return r.obs, success, failed


def _logps(model, ids_prompt, resp, dev):
    x = torch.tensor([ids_prompt + resp], device=dev)
    out = model(input_ids=x, logits_to_keep=len(resp) + 1, use_cache=False)
    return out.logits[0, :-1].float().log_softmax(-1)


def sdpo_consolidate(policy: OrnithPolicy, records: Sequence[Dict[str, Any]], tools, *, steps: int = 30,
                     prompts_per_step: int = 2, n: int = 4, lr: float = 1e-4, temperature: float = 1.0,
                     max_new_tokens: int = 160, seed: int = 0, log=print) -> List[Dict[str, float]]:
    model, tok, dev = policy.model, policy.tok, policy.device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    hist = []
    k = SD_CFG.distillation_topk
    for step in range(steps):
        t0 = time.time()
        recs = [records[rng.randrange(len(records))] for _ in range(prompts_per_step)]
        model.eval()
        items = []
        for rec in recs:
            prompt = policy.render(rec["messages"], tools)
            gens = policy.generate([prompt] * n, max_new_tokens=max_new_tokens, temperature=temperature,
                                   seed=seed * 7919 + step * 31 + len(items), adapter=True, logprobs=False)
            task = rebuild(rec)
            res = [outcome(task, g.text) for g in gens]
            for i, (g, (fb, ok, failed)) in enumerate(zip(gens, res)):
                sols = [gens[j].text for j in range(n) if j != i and res[j][1]]
                solution = TEMPLATES["solution_template"].format(successful_previous_attempt=sols[0]) if sols else ""
                feedback = TEMPLATES["feedback_template"].format(feedback_raw=fb) if (failed and not ok) else ""
                if not solution and not feedback:
                    continue                                             # self_distillation_mask = 0
                m = [dict(x) for x in rec["messages"]]
                m[-1]["content"] = TEMPLATES["reprompt_template"].format(prompt=m[-1]["content"], solution=solution,
                                                                       feedback=feedback)
                items.append((prompt, policy.render(m, tools), g.token_ids, ok))
        model.train()
        opt.zero_grad()
        n_tok = sum(len(r) for _, _, r, _ in items)
        tot = 0.0
        for sp, tp, resp, _ in items:
            if not resp:
                continue
            sp_ids = tok(sp, add_special_tokens=False).input_ids
            tp_ids = tok(tp, add_special_tokens=False).input_ids
            with torch.no_grad():
                t_full = _logps(model, tp_ids, resp, dev)                 # self-teacher (current weights), reprompted
            s_full = _logps(model, sp_ids, resp, dev)
            idx = s_full.detach().topk(k, dim=-1).indices
            s_top, t_top = s_full.gather(-1, idx), t_full.gather(-1, idx)
            mask = torch.ones(1, len(resp), device=dev)
            loss, _ = compute_self_distillation_loss(
                student_log_probs=None, teacher_log_probs=None, response_mask=mask, self_distillation_config=SD_CFG,
                student_topk_log_probs=s_top.unsqueeze(0), teacher_topk_log_probs=t_top.unsqueeze(0),
                loss_agg_mode="token-mean")
            (loss * len(resp) / max(1, n_tok)).backward()                 # token-mean over the whole batch
            tot += float(loss.detach()) * len(resp)
            del t_full, s_full
        if items:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        model.eval()
        h = {"step": step, "loss_token": tot / max(1, n_tok), "tokens": n_tok, "items": len(items),
             "successes": sum(1 for *_, ok in items if ok), "seconds": time.time() - t0}
        hist.append(h)
        log(f"[sdpo] step {step} jsd/token {h['loss_token']:.4f} items {len(items)} tokens {n_tok} {h['seconds']:.1f}s")
    return hist
