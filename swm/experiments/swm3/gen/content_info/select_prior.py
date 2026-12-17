"""content_info (c'): can a LIBRARY act as a prior that separates correct from consistent-but-wrong programs on a new
family (DreamCoder's P(p | L) used for selection)? Experimenter only, free.

Within each held-out family, all CONSISTENT proposals (no-knowledge arms A, A_esc, R_gen; both models, and Haiku only)
are scored by
  bits(p)              plain description length (Occam, no library)
  bits(p | L_stream)   zlib preset dictionary = the 25 stream programs (f200r final state)
  bits(p | L_eval)     correct programs of the OTHER held-out families (one per family)
  bits(p | L_base)     byte-matched inconsistent proposals of the other families (the generator's own style)
  excess(L) = bits(p | L_base) - bits(p | L)   (what L explains beyond style); nexcess = excess / bits(p)
  (the absolute excess grows with program length, and correct programs are longer: use the normalised one)
and AUC = P(score(correct) better than score(consistent-wrong)) within the family, averaged over families
(family-clustered bootstrap). The pooled-model AUC is CONFOUNDED by model style (most correct programs are Opus's,
most consistent-wrong ones Haiku's; the EVAL library is mostly Opus text): read the per-model rows. Distinct test outputs are what selection chooses between, so each test-output key is
represented once (its shortest program).
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compress as C  # noqa: E402


def auc(pos: list[float], neg: list[float]) -> float:
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else 0.5 if a == b else 0.0
    return s / (len(pos) * len(neg))


def ast_feats(p: str, S_stream, S_eval, S_base) -> dict:
    out = {}
    for m in (10, 20):
        ts = C.unit_sub(p, m)
        if not ts:
            out.update({f"ast{m}_stream_x": 0.0, f"ast{m}_eval_x": 0.0})
            continue
        sh = lambda S: len(ts & S[m]) / len(ts)  # noqa: E731
        out[f"ast{m}_stream_x"] = sh(S_stream) - sh(S_base)
        out[f"ast{m}_eval_x"] = sh(S_eval) - sh(S_base)
    return out


def main() -> None:
    rows, targets, eval_unit, base_pool, stream, helpers, std = C.load()
    nb = 25000
    L_stream = C.build(stream, min(nb, sum(len(x) for x in stream)), random.Random(1))[0]
    S_stream = C.lib_sub_of(stream)
    out = {}
    for label, models in (("all_models", {"haiku", "opus"}), ("haiku", {"haiku"}), ("opus", {"opus"})):
        fams = defaultdict(lambda: {"pos": {}, "neg": {}})
        for r in rows:
            if r["arm"] in C.CLEAN_ARMS and r["model"] in models and r["consistent"] and r["ctext"]:
                d = fams[r["fam"]]["pos" if r["correct"] else "neg"]
                k = r["test_out_key"] or "err"
                if k not in d or len(r["ctext"]) < len(d[k]):
                    d[k] = r["ctext"]
        per = defaultdict(dict)
        for f, d in fams.items():
            if not d["pos"] or not d["neg"]:
                continue
            ev = [eval_unit[g] for g in eval_unit if g != f]
            L_eval = C.build(ev, nb, random.Random(f))[0]
            bu = []
            rr = random.Random(f)
            for g in base_pool:
                if g != f and base_pool[g]:
                    bu += rr.sample(base_pool[g], min(3, len(base_pool[g])))
            Lb = C.build(bu, nb, random.Random(f))
            L_base, S_base = Lb[0], C.lib_sub_of(Lb[1])
            S_eval = C.lib_sub_of(ev)
            sc = {}
            for side in ("pos", "neg"):
                sc[side] = []
                for p in d[side].values():
                    pb = p.encode()
                    b0 = C.zbits(pb)
                    bs = C.zbits(pb, L_stream.encode()[-32768:])
                    be = C.zbits(pb, L_eval.encode()[-32768:])
                    bb = C.zbits(pb, L_base.encode()[-32768:])
                    sc[side].append({"occam": -b0, "stream": -bs, "eval": -be, "base": -bb,
                                     "excess_stream": bb - bs, "excess_eval": bb - be,
                                     "nexcess_stream": (bb - bs) / b0, "nexcess_eval": (bb - be) / b0,
                                     "ngain_eval": (b0 - be) / b0,
                                     **ast_feats(p, S_stream, S_eval, S_base),
                                     "ngain_stream": (b0 - bs) / b0, "ngain_base": (b0 - bb) / b0})
            for m in sc["pos"][0]:
                per[m][f] = auc([x[m] for x in sc["pos"]], [x[m] for x in sc["neg"]])
            per["_n"][f] = (len(d["pos"]), len(d["neg"]))
        out[label] = {"n_fam": len(per["occam"]), "n_pos_neg": {str(f): v for f, v in per["_n"].items()},
                      **{m: C.boot(v) for m, v in per.items() if m != "_n"}}
    (C.RES / "select_prior.json").write_text(json.dumps(out, indent=1))
    for label, v in out.items():
        print(label, v["n_fam"], {m: tuple(round(x, 3) for x in t) for m, t in v.items() if m not in ("n_fam", "n_pos_neg")})


if __name__ == "__main__":
    main()
