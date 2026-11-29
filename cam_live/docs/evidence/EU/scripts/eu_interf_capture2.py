"""EU in-run adapter interference, step 1: as eu_interf_capture.py, plus the belief the INITIAL core would give the bridge
at every prior call (the agent's initial experiential weights and base LoRA embeddings, saved just before the warm
start loads the learned checkpoint; no persistent state), so that the learned core's effect on the bridge's
conditioning can be separated from the bridge's and LoRA's own (eu_interf_score.py, latent0).

usage: EU_CAPTURE=<out.pkl> python eu_interf_capture2.py workshop <harness run args incl. --init-from CKPT>"""
import inspect
import os
import pickle
import sys

import torch

import cam_live.agent as A
import cam_live.predict.candidates as C

OUT = os.environ["EU_CAPTURE"]
_orig = C.action_prior_scores
_init_from = A.CamLiveAgent.init_from
INIT = {}


def _names(model):
    lora = {id(p) for p in model.backbone.lora_parameters()}
    return [n for n, p in model.named_parameters() if n.startswith("exp.") or id(p) in lora]


def _snap_init(self, path, mode="weights", **kw):
    m = self.model
    for n, p in m.named_parameters():
        if n in set(_names(m)):
            INIT[n] = p.detach().clone()
    INIT.update({n: torch.zeros_like(v) for n, v in INIT.items() if n.endswith("lora_B")})
    return _init_from(self, path, mode, **kw)


@torch.no_grad()
def _initial_belief(agent):
    m = agent.model
    named = dict(m.named_parameters())
    keep = {n: named[n].detach().clone() for n in INIT}
    try:
        for n, v in INIT.items():
            named[n].copy_(v)
        m.backbone.mark_adapters_updated()
        b0 = m.core_forward(m.tokenize([list(agent._items())]), None).b
    finally:
        for n, v in keep.items():
            named[n].copy_(v)
        m.backbone.mark_adapters_updated()
    return b0.detach().float().cpu()


def _wrapped(model, prompt, actions, *, latent=None, max_tokens=768, pieces_fn=None):
    sc = _orig(model, prompt, actions, latent=latent, max_tokens=max_tokens, pieces_fn=pieces_fn)
    try:
        agent = inspect.currentframe().f_back.f_locals.get("self")
        task = getattr(agent, "task", None)
        row = {"objective_id": getattr(task, "objective_id", ""), "family": getattr(task, "family", ""),
               "n_decision": int(getattr(agent, "n_decisions", -1)), "prompt": prompt,
               "pieces": [tuple((pieces_fn or C.prior_pieces)(a)) for a in actions],
               "actions": [a.to_dict() for a in actions], "max_tokens": int(max_tokens),
               "latent": None if latent is None else latent.detach().float().cpu(),
               "latent0": _initial_belief(agent) if INIT else None, "scores": sc}
        with open(OUT, "ab") as f:
            pickle.dump(row, f)
    except Exception as e:  # noqa: BLE001 - capture must never change the run
        print("capture error", type(e).__name__, e, file=sys.stderr, flush=True)
    return sc


C.action_prior_scores = _wrapped
A.CamLiveAgent.init_from = _snap_init

if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "workshop":
        from cam_live.eval.workshop import main
    else:
        from cam_live.eval.competence import main
    sys.exit(main(rest))
