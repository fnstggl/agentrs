"""Goal-relevant action ranking of ServiceLab runs (evaluation only): for every decision with at least one progress
action and one other action among its candidates, the within-decision AUC of a score against the oracle's labels
(installing a still-needed component of the feature's closure with its compatible variant and its prerequisites
present). Scores: CAM's learned utility U (``lcl_U``), the base distribution (pi_base), the executed distribution (mu).
The state before each decision is rebuilt from the world's mechanics and the executed actions of the objective.

    python sl_ranking.py RUN_DIR [RUN_DIR ...] --world 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cam_live.eval.servicelab import World, normalise  # noqa: E402


def auc(scores: List[float], labels: List[bool]) -> Optional[float]:
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    w = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return w / (len(pos) * len(neg))


def run_ranking(run_dir: str, world: int, features: List[str]) -> Dict[str, Any]:
    w = World.make(world)
    out = {"U": [], "p_base": [], "mu": [], "n_decisions": 0}
    for i, odir in enumerate(sorted(glob.glob(os.path.join(run_dir, "obj*")))):
        if i >= len(features):
            break
        feat = features[i]
        need = w.closure(w.requires[feat])
        installed: Dict[str, str] = {}
        if not os.path.exists(os.path.join(odir, "decisions.jsonl")):
            continue
        for line in open(os.path.join(odir, "decisions.jsonl")):
            x = json.loads(line)
            dec = x.get("data", x).get("decision", x.get("data", x))
            lc = ((dec.get("diagnostics") or {}).get("selection") or {}).get("lcl") or {}
            cands = dec.get("candidates", [])
            labels, U = [], []
            for c in cands:
                op, a = normalise(c["action"]["operation"], c["action"].get("arguments") or {})
                comp = a.get("component", "")
                labels.append(op == "servicelab.install" and comp in need and comp not in installed
                              and a.get("variant") == w.good_variant.get(comp)
                              and all(p in installed for p in w.prereqs.get(comp, [])))
                U.append((c.get("extras") or {}).get("lcl_U"))
            out["n_decisions"] += 1
            if all(u is not None for u in U):
                v = auc(U, labels)
                if v is not None:
                    out["U"].append(v)
            for key, vec in (("p_base", lc.get("p_base")), ("mu", dec.get("probabilities"))):
                if vec and len(vec) == len(labels):
                    v = auc(list(vec), labels)
                    if v is not None:
                        out[key].append(v)
            ch = dec.get("chosen") or {}
            op, a = normalise(ch.get("operation", ""), ch.get("arguments") or {})
            comp = a.get("component", "")
            if op == "servicelab.install" and comp not in installed and a.get("variant") == w.good_variant.get(comp) \
                    and all(p in installed for p in w.prereqs.get(comp, [])):
                installed[comp] = a.get("variant")              # the executed action installed it (mechanics)
    return {k: (sum(v) / len(v) if isinstance(v, list) and v else v) for k, v in out.items()} | {
        "n_ranked": {k: len(v) for k, v in out.items() if isinstance(v, list)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--world", type=int, default=0)
    a = ap.parse_args()
    for r in a.runs:
        res = json.load(open(r + ".json"))
        print(json.dumps({"run": os.path.basename(r), **run_ranking(r, a.world, res["plan"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
