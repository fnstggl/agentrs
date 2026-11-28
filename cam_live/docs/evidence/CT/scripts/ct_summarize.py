"""CT: tables from ct_replay.py outputs, plus the per-record split of the novelty NLL gap (goal + newest 3 minus the
full window) into records whose returned content repeats an item that only the OLDER window holds (exact text, the
information a truncation removes) and the rest.

    python ct_summarize.py OUT1.json [OUT2.json ...] > table.md
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional


def older_only(source: str) -> List[bool]:
    """Per record with returned items (the order of evaluate_records in ct_replay.window_measure): does an exact copy
    of a returned item sit in the context but not in the goal + newest 3?"""
    from cam_live.credit.replay import SqliteExperienceStore
    from cam_live.predict.content import returned_items
    work = tempfile.mkdtemp(prefix="ct_sum_")
    for suffix in ("", "-wal"):
        if os.path.exists(source + suffix):
            shutil.copyfile(source + suffix, os.path.join(work, "s.sqlite" + suffix))
    if os.path.isdir(source + ".blobs"):
        shutil.copytree(source + ".blobs", os.path.join(work, "s.sqlite.blobs"))
    st = SqliteExperienceStore(os.path.join(work, "s.sqlite"), durable=False)
    recs = sorted([r for r in st.all() if r.result is not None and r.decision is not None], key=lambda r: r.seq)
    out = []
    for r in recs:
        if not r.post_item_refs:
            continue
        ctx = st.items(r.context_item_refs)
        cut = ctx if len(ctx) <= 4 else [ctx[0]] + ctx[-3:]
        full = {(it.text or "").strip() for it in ctx} - {""}
        short = {(it.text or "").strip() for it in cut} - {""}
        rets = [(it.text or "").strip() for it in returned_items(st, r) if (it.text or "").strip()]
        out.append(any(t in full and t not in short for t in rets))
    st.close()
    shutil.rmtree(work, ignore_errors=True)
    return out


def mean(xs: List[Optional[float]]) -> Optional[float]:
    v = [x for x in xs if x is not None]
    return sum(v) / len(v) if v else None


def split_gap(meas: Dict[str, Any], flags: List[bool]) -> Dict[str, Any]:
    if "per_record_novelty_nll" not in meas.get("full", {}):
        return {}
    f, c = meas["full"]["per_record_novelty_nll"], meas["cut3"]["per_record_novelty_nll"]
    rows = [(cc - ff, fl) for ff, cc, fl in zip(f, c, flags) if ff is not None and cc is not None]
    old = [d for d, fl in rows if fl]
    rest = [d for d, fl in rows if not fl]
    fo = [ff for ff, fl in zip(f, flags) if fl and ff is not None]
    co = [cc for cc, fl in zip(c, flags) if fl and cc is not None]
    return {"n_older_only": len(old), "gap_older_only": mean(old), "nll_full_older_only": mean(fo),
            "nll_cut3_older_only": mean(co), "n_rest": len(rest), "gap_rest": mean(rest)}


def fmt(x: Any, d: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{d}g}" if abs(x) < 1e-2 and x != 0 else f"{x:.{d}f}"
    return str(x)


def main() -> int:
    flags_cache: Dict[str, List[bool]] = {}
    for path in sys.argv[1:]:
        res = json.load(open(path))
        for arm in res:
            stores = arm.get("stores") or [dict(arm, source=arm.get("source"))]
            for si, st in enumerate(stores):
                src = st["source"]
                if src not in flags_cache:
                    flags_cache[src] = older_only(src)
                name = os.path.basename(os.path.dirname(src))
                pre = st.get("prequential", {})
                print(f"### {os.path.basename(path)} arm={arm['arm']} store {si} {name}")
                print("prequential:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in pre.items()}))
                for key in ("heldout", "final"):
                    m = st.get(key)
                    if not m:
                        continue
                    sp = split_gap(m, flags_cache[src])
                    print(f"{key}: novelty full {fmt(m['full']['novelty_nll'])} cut3 {fmt(m['cut3']['novelty_nll'])} | "
                          f"result {fmt(m['full']['result_nll'])} / {fmt(m['cut3']['result_nll'])} | "
                          f"recall {fmt(m['full']['recall_nll'])} / {fmt(m['cut3']['recall_nll'])} | "
                          f"world {fmt(m['full']['world_nll'])} / {fmt(m['cut3']['world_nll'])} | "
                          f"IMP content {fmt(m['full']['imp_content_nll'])} / {fmt(m['cut3']['imp_content_nll'])}")
                    print(f"{key} split:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sp.items()}),
                          "spearman(pred, target) full:", fmt(m.get("novelty_spearman_full")))
                for key in ("sensitivity_initial", "sensitivity_final"):
                    if st.get(key):
                        print(key, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in st[key].items()}))
                for key in ("collapse_initial", "collapse_final"):
                    if st.get(key):
                        print(key, json.dumps(st[key]))
                if st.get("decision_beliefs_final"):
                    print("decision beliefs final", json.dumps(st["decision_beliefs_final"]))
                if st.get("information_value"):
                    print("IV", json.dumps({k: v for k, v in st["information_value"].items() if k != "rows"}))
                if st.get("candidate_novelty"):
                    print("candidate novelty", json.dumps(st["candidate_novelty"]["by_repeats"]),
                          "spearman(chosen pred, repeats)", fmt(st["candidate_novelty"]["spearman_chosen_pred_vs_repeats"]))
                print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
