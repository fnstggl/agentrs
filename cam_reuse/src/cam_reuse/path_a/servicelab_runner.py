"""Ornith acting in ServiceLab, several episodes in lockstep (one batched generate call per step).

Used for every Ornith arm: frozen Ornith (A), Ornith with written experience in context (the written-memory
control / OEL's in-context baseline), and Ornith with a consolidated LoRA adapter and no experience in context
(Path A's weights-only condition). Each decision is recorded in the common experience store with the generated
text, its token log-probabilities and the prompt hash, and returned as an OEL "deployment" record (the context the
policy acted in, without any experience block) for consolidation.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import cam_reuse  # noqa: F401
import lc_items  # type: ignore  (CAM Live's ServiceLab tool descriptors)
from cam_live.native_format import native_tools
from cam_live.predict.lc import realised_return

from ..envs.servicelab import ServiceLabTask
from ..experience import Behaviour, Candidate, ExperienceStore, Step
from ..lifetime import GAMMA_EVAL, EpisodeSummary
from .ornith_policy import OrnithPolicy, parse_call

TOOLS = native_tools(lc_items.tools())


@dataclass
class Slot:
    task: ServiceLabTask
    lifetime: str
    index: int
    experience: str = ""                       # text placed in context ("" = none)
    history: List[tuple] = field(default_factory=list)      # [(call dict, tool response)]
    rounds: List[tuple] = field(default_factory=list)       # OEL rounds [(input obs, raw output)]
    obs: str = ""
    rewards: List[float] = field(default_factory=list)
    chose_good: List[float] = field(default_factory=list)
    invalid: int = 0
    t_ach: Optional[int] = None
    t0: float = field(default_factory=time.time)
    deploy: List[Dict[str, Any]] = field(default_factory=list)


def final_feedback(s: Slot) -> str:
    t = s.task
    if s.t_ach is not None:
        return f"Result: the objective was achieved after {s.t_ach + 1} actions (feature check passed: {t.feature})."
    return (f"Result: the objective was NOT achieved within {t.ep.budget} actions; the acceptance check passes "
            f"{int(round(t.pass_share() * 2))} of 2 tests.")


def run_batch(policy: OrnithPolicy, slots: Sequence[Slot], *, agent: str, adapter: bool, temperature: float = 1.0,
              max_new_tokens: int = 160, store: Optional[ExperienceStore] = None, seed: int = 0,
              model_info: Optional[Dict[str, str]] = None,
              adapter_of: Optional[Dict[int, str]] = None) -> List[EpisodeSummary]:
    """adapter_of: {slot index: PEFT adapter name} for a mixed-adapter batch (one LoRA per world)."""
    for s in slots:
        s.obs = s.task.initial_obs()
    step = 0
    while True:
        live = [s for s in slots if not s.task.done]
        if not live:
            break
        prompts, msgs_noexp = [], []
        for s in live:
            prompts.append(policy.render(policy.messages(s.task.objective, s.history, s.obs, s.experience), TOOLS))
            msgs_noexp.append(policy.messages(s.task.objective, s.history, s.obs, ""))
        names = [adapter_of[slots.index(s)] for s in live] if adapter_of else None
        gens = policy.generate(prompts, max_new_tokens=max_new_tokens, temperature=temperature,
                               seed=seed * 100003 + step, adapter=adapter, adapter_names=names)
        for s, g, pr, mn in zip(live, gens, prompts, msgs_noexp):
            call = parse_call(g.text)
            idx, why = s.task.match(call)
            cands = s.task.candidates()
            good = s.task.oracle()["good"]             # evaluation only
            t = s.task.ep.t
            if idx is None:
                res = s.task.step_invalid(why)
                s.invalid += 1
                s.chose_good.append(0.0)
                cands = cands + [Candidate(text=json.dumps(call or {"raw": g.text[-200:]}, sort_keys=True),
                                           op="invalid", provenance="ornith")]
                idx_rec = len(cands) - 1
                call_hist = call or {"name": "none", "arguments": {}}
            else:
                res = s.task.step(cands[idx])
                s.chose_good.append(float(good[idx]))
                idx_rec = idx
                call_hist = {"name": cands[idx].op, "arguments": dict(cands[idx].args)}
            s.rewards.append(res.reward)
            if res.achieved:
                s.t_ach = t
            s.rounds.append((s.obs, g.text))
            s.deploy.append({"messages": mn, "response": g.text, "world": s.task.world_seed,
                             "feature": s.task.feature, "t": t, "reward": res.reward, "next_obs": res.obs})
            if store is not None:
                store.append(Step(
                    lifetime=s.lifetime, episode=f"{s.lifetime}/o{s.index:03d}", t=t, objective=s.task.objective,
                    env=s.task.env_id, obs=s.obs, candidates=cands, action=idx_rec,
                    behaviour=Behaviour(policy=agent, version=(adapter_of or {}).get(slots.index(s),
                                                                                       (model_info or {}).get("adapter", "")),
                                        generated=g.text, token_logprobs=g.token_logprobs, temperature=temperature,
                                        prompt_sha256=hashlib.sha256(pr.encode()).hexdigest()),
                    next_obs=res.obs, status=res.status, failure_class=res.failure_class, reward=res.reward,
                    done=res.done, achieved=res.achieved, authorization="servicelab:offline-simulated",
                    model=dict(model_info or {}),
                    extra={"world": s.task.world_seed, "feature": s.task.feature, "experience_in_context":
                           bool(s.experience), "prompt_tokens": g.prompt_tokens}))
            s.history.append((call_hist, res.obs))
            s.obs = res.obs
        step += 1
    out = []
    for s in slots:
        t = s.task
        out.append(EpisodeSummary(
            lifetime=s.lifetime, episode=f"{s.lifetime}/o{s.index:03d}", index=s.index, world=t.world_seed,
            feature=t.feature, agent=agent, achieved=s.t_ach is not None, t_achieved=s.t_ach,
            decisions=len(s.rewards), verified_return=realised_return(0, s.rewards, s.t_ach, GAMMA_EVAL),
            pass_share=t.pass_share(), mass_good=float("nan"),
            chose_good=float(np.mean(s.chose_good)) if s.chose_good else 0.0, seconds=time.time() - s.t0,
            extra={"invalid": s.invalid, "experience_chars": len(s.experience)}))
    return out
