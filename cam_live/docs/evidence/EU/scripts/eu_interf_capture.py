"""EU adapter interference, step 1: run a harness (workshop | competence) unchanged and record, at every backbone-prior
call, exactly what the prior was read from: the reasoned prompt, each candidate's (prefix, head, tail) pieces, the
belief b passed to the bridge, the objective and family. The scores the agent uses are the unmodified ones.

usage: EU_CAPTURE=<out.pkl> python eu_interf_capture.py workshop|competence <harness run args...>"""
import inspect
import os
import pickle
import sys

import cam_live.predict.candidates as C

OUT = os.environ["EU_CAPTURE"]
_orig = C.action_prior_scores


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
               "scores": sc}
        with open(OUT, "ab") as f:
            pickle.dump(row, f)
    except Exception as e:  # noqa: BLE001 - capture must never change the run
        print("capture error", type(e).__name__, e, file=sys.stderr, flush=True)
    return sc


C.action_prior_scores = _wrapped

if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "workshop":
        from cam_live.eval.workshop import main
    else:
        from cam_live.eval.competence import main
    sys.exit(main(rest))
