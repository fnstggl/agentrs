"""CT: what the real runtime recorded in a staging run with section history_cpc on and change request CT-1 applied
(a patched copy): per decision, the learned novelty of every candidate (``extras['hcpc_novelty']``) next to CB's
count-based outcome novelty (``novelty_logp``, ``novelty_repeats``), and the learner's history_cpc updates.

    python ct_staging.py RUN_DIR_OR_STORE [--learner-log PATH] --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional


def spearman(a: List[float], b: List[float]) -> Optional[float]:
    if len(a) < 4:
        return None

    def rank(xs: List[float]) -> List[float]:
        o = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den > 0 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from cam_live.credit.replay import SqliteExperienceStore
    src = a.store
    work = tempfile.mkdtemp(prefix="ct_stg_")
    for suffix in ("", "-wal"):
        if os.path.exists(src + suffix):
            shutil.copyfile(src + suffix, os.path.join(work, "s.sqlite" + suffix))
    if os.path.isdir(src + ".blobs"):
        shutil.copytree(src + ".blobs", os.path.join(work, "s.sqlite.blobs"))
    st = SqliteExperienceStore(os.path.join(work, "s.sqlite"), durable=False)
    recs = sorted([r for r in st.all() if r.decision is not None], key=lambda r: r.seq)
    rows: List[Dict[str, Any]] = []
    for r in recs:
        cands = r.decision.candidates
        hc = [c.extras.get("hcpc_novelty") for c in cands]
        if not cands or any(x is None for x in hc):
            rows.append({"seq": r.seq, "op": r.decision.chosen.operation, "recorded": False, "n_cand": len(cands)})
            continue
        ci = r.decision.chosen_index
        nl = [c.extras.get("novelty_logp") for c in cands]
        rp = [c.extras.get("novelty_repeats", 0.0) for c in cands]
        rows.append({"seq": r.seq, "op": r.decision.chosen.operation, "recorded": True, "n_cand": len(cands),
                     "chosen_hcpc": hc[ci], "cand_hcpc_mean": sum(hc) / len(hc), "cand_hcpc_max": max(hc),
                     "chosen_repeats": rp[ci], "chosen_novelty_logp": nl[ci],
                     "spearman_hcpc_vs_count_novelty": spearman([float(x) for x in hc],
                                                                [float(x if x is not None else 0.0) for x in nl]),
                     "spearman_hcpc_vs_repeats": spearman([float(x) for x in hc], [-float(x or 0.0) for x in rp]),
                     "hcpc": hc, "novelty_logp": nl, "repeats": rp})
    rec = [x for x in rows if x["recorded"]]
    rep = [x for x in rec if (x["chosen_repeats"] or 0) > 0]
    first = [x for x in rec if not (x["chosen_repeats"] or 0)]
    mean = lambda v: sum(v) / len(v) if v else None                                    # noqa: E731
    summ = {"decisions": len(rows), "recorded": len(rec),
            "chosen_hcpc_first_time": mean([x["chosen_hcpc"] for x in first]), "n_first": len(first),
            "chosen_hcpc_repeat": mean([x["chosen_hcpc"] for x in rep]), "n_repeat": len(rep),
            "within_decision_spearman_hcpc_vs_count_novelty": mean([x["spearman_hcpc_vs_count_novelty"] for x in rec
                                                                    if x["spearman_hcpc_vs_count_novelty"] is not None]),
            "within_decision_spearman_hcpc_vs_minus_repeats": mean([x["spearman_hcpc_vs_repeats"] for x in rec
                                                                   if x["spearman_hcpc_vs_repeats"] is not None]),
            "hcpc_first_half": mean([x["chosen_hcpc"] for x in rec[:len(rec) // 2]]),
            "hcpc_second_half": mean([x["chosen_hcpc"] for x in rec[len(rec) // 2:]])}
    json.dump({"store": src, "summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))
    st.close()
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
