"""Offline replay of existing live dev traces into the software map ($0, no model call; round 3, Team MAP).

    PYTHONPATH=swm/src python -m swm2.map.replay [--out swm/archaeology/raw/P2_map] [--work /tmp/...]

Reads the episode files of live A (``results/p2_dev/acceptance/A/ab_live/system``) and live E (``.../E/ab_live/
system_on`` and ``system_off``) read-only: only ``ref`` (checked to be a development task before anything else is
read), ``scope``, ``instruction`` (used only to classify value origins and for the leak check) and ``transitions``.
Never ``feedback``. Builds the map with ``MapBuilder.for_ab`` into a fresh map repository under ``--work``, twice,
and writes to ``--out``:

* ``replay_stats.json``: inputs (with ``refused_hosts``: calls to hosts AB does not document, left out, counts only),
  map size (overall and per service), card sizes over every episode's (instruction, scope),
  retrieval-mode cards (scope unknown), A -> E coverage, determinism, leak checks;
* ``cards/example_1.txt``, ``cards/example_2.txt``: two cards built without any instruction (services named only);
* ``map/<service>.json`` and ``map/<service>.md``: the exported map.

Nothing under ``results/`` is written.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from swm2.knowledge.schema import approx_tokens

from .l0 import MapBuilder, map_size, value_like_tokens
from .plugin import map_card
from .render import render_card, render_markdown
from .store import MapStore
from .traces import load_dev_traces

TRACK = Path(__file__).resolve().parents[3]
ACC = TRACK / "results" / "p2_dev" / "acceptance"
RUNS = [("A", ACC / "A" / "ab_live" / "system"), ("E_on", ACC / "E" / "ab_live" / "system_on"),
        ("E_off", ACC / "E" / "ab_live" / "system_off")]


def _shingles(texts: list[str], n: int = 5) -> set[str]:
    out = set()
    for t in texts:
        w = " ".join(t.lower().split()).split(" ")
        out |= {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    return out


def _build(traces: list) -> MapBuilder:
    b = MapBuilder.for_ab()
    for tr, ref, scope in traces:
        b.observe(tr, scope=scope, ref=ref)
    return b


def _stats(xs: list[int]) -> dict[str, Any]:
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "min": min(xs), "median": statistics.median(xs), "mean": round(statistics.mean(xs), 1),
            "max": max(xs)}


def replay(out: Path, work: Path, budget: int = 600) -> dict[str, Any]:
    t0 = time.time()
    traces, counts = load_dev_traces(RUNS)
    by_run: dict[str, int] = {}
    for tr, _, _ in traces:
        by_run[tr.trace_id.split("/", 1)[0]] = by_run.get(tr.trace_id.split("/", 1)[0], 0) + 1
    b1 = _build(traces)
    pays = b1.payloads()
    build_s = round(time.time() - t0, 2)
    # ---------------------------------------------------------------- store (twice: determinism)
    s1 = MapStore.open(work / "map_run1")
    s2 = MapStore.open(work / "map_run2")
    c1 = s1.write(pays, message="replay: live A/E dev traces", t=0)
    pays2 = _build(traces).payloads()
    c2 = s2.write(pays2, message="replay: live A/E dev traces", t=0)
    rev = _build(list(reversed(traces))).payloads()
    determinism = {"payloads_equal": json.dumps(pays, sort_keys=True) == json.dumps(pays2, sort_keys=True),
                   "content_digest_run1": s1.repo.content_digest(), "content_digest_run2": s2.repo.content_digest(),
                   "commits": [c1, c2], "reverse_order_payloads_equal":
                       json.dumps(pays, sort_keys=True) == json.dumps(rev, sort_keys=True),
                   "reverse_order_counts_equal": map_size(pays) == map_size(rev),
                   "reverse_order_content_digest_equal": None}
    determinism["content_digest_equal"] = determinism["content_digest_run1"] == determinism["content_digest_run2"]
    s3 = MapStore.open(work / "map_run3_reversed")
    s3.write(rev, message="replay: live A/E dev traces", t=0)
    determinism["reverse_order_content_digest_equal"] = s3.repo.content_digest() == determinism["content_digest_run1"]
    stored = s1.payloads("automationbench")
    # ---------------------------------------------------------------- size
    per_service = {}
    for s, p in sorted(pays.items()):
        sz = map_size({s: p})
        md = render_markdown(p)
        per_service[s] = {"episodes": p["n_episodes"], "calls": p["n_calls"], "routes": sz["routes"],
                          "write_routes": sz["write_routes"], "arg_fields": sz["arg_fields"],
                          "error_templates": sz["error_templates"], "error_fix": sz["error_fix"],
                          "edges": sz["edges"], "edges_read_write": sz["edges_read_write"],
                          "json_bytes": sz["payload_bytes"], "markdown_tokens": approx_tokens(md),
                          "scopes": p["scopes"]}
    total = map_size(pays)
    total["markdown_tokens"] = sum(v["markdown_tokens"] for v in per_service.values())
    # ---------------------------------------------------------------- cards per episode (scope known) and retrieval
    card_tok, n_serv, modes, full_tok = [], [], {}, []
    cards: list[str] = []
    for tr, _, scope in traces:
        text, info = map_card(stored, instruction=tr.instruction, scope=scope, budget_tokens=budget)
        card_tok.append(approx_tokens(text))
        n_serv.append(len(info.get("services", [])))
        modes[info["mode"]] = modes.get(info["mode"], 0) + 1
        cards.append(text)
        full, _ = map_card(stored, instruction=tr.instruction, scope=scope, budget_tokens=10 ** 6)
        full_tok.append(approx_tokens(full))
    ret_tok, ret_serv, ret_cards = [], [], []
    for tr, _, _ in traces:
        text, info = map_card(stored, instruction=tr.instruction, scope="ab/unseen_scope", budget_tokens=budget)
        assert info["mode"] == "retrieval"
        ret_tok.append(approx_tokens(text))
        ret_serv.append(len(info.get("services", [])))
        ret_cards.append(text)
    # ---------------------------------------------------------------- A -> E coverage (map from A only)
    a_tr = [x for x in traces if x[0].trace_id.startswith("A/")]
    e_tr = [x for x in traces if not x[0].trace_id.startswith("A/")]
    a_pays = _build(a_tr).payloads()
    e_pays = _build(e_tr).payloads()
    e_calls = sum(r["calls"] for p in e_pays.values() for r in p["routes"].values())
    e_calls_known = sum(r["calls"] for s, p in e_pays.items() for k, r in p["routes"].items()
                        if k in a_pays.get(s, {}).get("routes", {}))
    e_err = [(s, k, t) for s, p in e_pays.items() for k, r in p["routes"].items() for t in r["errors"]]
    e_err_known = [x for x in e_err if x[2] in a_pays.get(x[0], {}).get("routes", {}).get(x[1], {}).get("errors", {})]
    e_err_n = sum(p["routes"][k]["errors"][t]["n"] for s, k, t in e_err for p in [e_pays[s]])
    e_err_known_n = sum(e_pays[s]["routes"][k]["errors"][t]["n"] for s, k, t in e_err_known)
    a_fix = {(f["route"], f["error"]) for p in a_pays.values() for f in p["error_fix"].values()}
    e_err_with_a_fix = sum(e_pays[s]["routes"][k]["errors"][t]["n"] for s, k, t in e_err if (k, t) in a_fix)
    coverage = {"map_from": "A (52 episodes)", "evaluated_on": f"E on+off ({len(e_tr)} episodes)",
                "e_service_calls": e_calls, "e_calls_on_routes_in_A_map": e_calls_known,
                "e_route_coverage": round(e_calls_known / e_calls, 3) if e_calls else None,
                "e_error_calls": e_err_n, "e_error_calls_with_template_in_A_map": e_err_known_n,
                "e_error_calls_with_a_fix_in_A_map": e_err_with_a_fix,
                "e_services_not_in_A_map": sorted(set(e_pays) - set(a_pays))}
    # ---------------------------------------------------------------- leak checks
    instr_sh = _shingles([tr.instruction for tr, _, _ in traces])
    blob_md = "\n".join(render_markdown(p) for p in pays.values())
    blob_json = json.dumps(pays, sort_keys=True)
    texts = {"markdown": blob_md.lower(), "json": blob_json.lower(), "cards": "\n".join(cards).lower(),
             "retrieval_cards": "\n".join(ret_cards).lower()}
    leaks = {k: sum(1 for sh in instr_sh if sh in v) for k, v in texts.items()}
    vals = {k: value_like_tokens(v) for k, v in {"markdown": blob_md, "cards": "\n".join(cards)}.items()}
    leak = {"instruction_5gram_shingles": len(instr_sh), "shingles_found": leaks,
            "value_like_tokens": {k: len(v) for k, v in vals.items()},
            "value_like_token_kinds": {k: sorted({("email" if "@" in t else "digits5" if any(c.isdigit() for c in t)
                                                   and len([c for c in t if c.isdigit()]) >= 5 else "id-like")
                                                  for t in v}) for k, v in vals.items()}}
    # ---------------------------------------------------------------- examples (no instruction: app names only)
    ex1, info1 = map_card(stored, instruction="", scope="ab/sales", budget_tokens=budget)
    ex2, info2 = render_card([stored[s] for s in ("slack", "sheets") if s in stored], budget)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cards").mkdir(exist_ok=True)
    (out / "cards" / "example_1.txt").write_text(ex1 + "\n")
    (out / "cards" / "example_2.txt").write_text(ex2 + "\n")
    shutil.rmtree(out / "map", ignore_errors=True)        # this script's own output: no stale service files
    exported = s1.export_files(out / "map", "automationbench")
    report = {"inputs": {"runs": [str(d.relative_to(TRACK)) for _, d in RUNS], "counts": counts,
                         "episodes_by_run": by_run, "transitions": b1.stats.steps,
                         "mapped_steps": b1.stats.mapped_steps, "build_seconds": build_s,
                         # calls to hosts AB does not document (l0.AB_SERVICES): left out of the map; counts only
                         "refused_hosts": {"calls": sum(b1.stats.refused_hosts.values()),
                                           "distinct_services": len(b1.stats.refused_hosts)},
                         "read_fields": ["ref", "scope", "instruction", "transitions"], "feedback_read": False},
              "size": total, "per_service": per_service,
              "cards_scope_known": {"budget": budget, "tokens": _stats(card_tok), "services": _stats(n_serv),
                                    "modes": modes, "uncapped_tokens": _stats(full_tok)},
              "cards_scope_unknown_retrieval": {"budget": budget, "tokens": _stats(ret_tok),
                                                "services": _stats(ret_serv)},
              "coverage_A_to_E": coverage, "determinism": determinism, "leak_checks": leak,
              "examples": {"example_1": {"how": "scope ab/sales, no instruction (services ranked by episodes)",
                                         "services": info1.get("services"), "tokens": approx_tokens(ex1)},
                           "example_2": {"how": "services slack and sheets, no instruction",
                                         "services": info2.get("services"), "tokens": approx_tokens(ex2)}},
              "exported_files": len(exported), "map_repo_head": s1.head, "cost_usd": 0.0}
    (out / "replay_stats.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--out", default=str(TRACK / "archaeology" / "raw" / "P2_map"))
    ap.add_argument("--work", default="")
    ap.add_argument("--budget", type=int, default=600)
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="swm2_map_replay_") as tmp:
        rep = replay(Path(a.out), Path(a.work) if a.work else Path(tmp), a.budget)
    print(json.dumps({k: rep[k] for k in ("size", "cards_scope_known", "coverage_A_to_E", "determinism",
                                          "leak_checks")}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
