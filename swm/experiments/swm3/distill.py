"""Distil generic, cross-family principles from a learned store into <root>/control/principles.md (one LLM call).

The model only PROPOSES. A principle is kept only if it cites entry ids that exist in the store and whose source
episodes span at least --min-families distinct task refs, is short, and carries no instance data (no digit runs,
quotes, e-mail addresses). Provenance is written to control/principles.json.

    python experiments/swm3/distill.py --root DIR --run-id p3x_dev_<name> --cap 0.10 [--max 12]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))

PROMPT = """Below are knowledge entries an agent wrote while doing {n_tasks} different jobs in one software workspace
(sales operations across mail, chat, CRM, documents, spreadsheets, scheduling and e-signature services). Each line is
[id] (kind; task families it was learned from) statement.

Write at most {k} PRINCIPLES that would help the agent on a NEW job of a different kind in the same workspace.
A principle must:
- be supported by entries from at least {m} different task families (cite their ids);
- be generic: about how this workspace and its jobs work in general (where governing instructions tend to live and
  which source wins when two disagree, how to tell what the finished end state must contain, which services are
  often unavailable and what to do then, API conventions that recur, verification habits, typical traps);
- name no person, company, record, date, amount or identifier, and not be specific to one kind of job;
- be one sentence, imperative or declarative, at most 35 words;
- not tell the agent to stop reading or to act early: only say what tends to be true and what to check.
Order them by how often they would matter. Reply with JSON only:
{{"principles": [{{"text": "...", "entries": ["id", ...]}}, ...]}}

Entries:
{entries}"""


def load_entries(root: Path) -> tuple[list[dict], dict[str, str]]:
    ep_ref = {}
    for line in (root / "journal.jsonl").read_text().splitlines():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if j.get("kind") == "task_start":
            ep_ref[j["episode"]] = j.get("ref", "")
    out = []
    for kind in ("rule", "fact", "procedure"):
        for f in sorted(glob.glob(str(root / "knowledge" / "entries" / kind / "*.md"))):
            head = Path(f).read_text().split("\n---", 1)[0]
            d = {}
            for line in head.splitlines():
                if ": " in line and not line.startswith(" "):
                    k, v = line.split(": ", 1)
                    d[k.strip()] = v.strip()
            if d.get("status") in ("retired", "contradicted") or not d.get("brief"):
                continue
            ev = []
            for key in ("derived_from", "evidence_for"):
                try:
                    ev += json.loads(d.get(key, "[]"))
                except json.JSONDecodeError:
                    pass
            fams = sorted({ep_ref.get(str(x).split(":")[1], "") for x in ev if str(x).count(":") >= 1} - {""})
            out.append({"id": d.get("id", Path(f).stem), "kind": kind, "brief": d["brief"], "families": fams})
    return out, ep_ref


def valid(p: dict, by_id: dict[str, dict], min_families: int) -> str:
    text, ids = str(p.get("text", "")).strip(), [x for x in p.get("entries", []) if x in by_id]
    if not text or len(text.split()) > 40:
        return "length"
    if re.search(r"\d{3,}|@|\"|'[A-Z]", text):
        return "instance_data"
    fams = {f for i in ids for f in by_id[i]["families"]}
    if len(fams) < min_families:
        return f"families<{min_families}"
    p["entries"], p["families"], p["text"] = ids, sorted(fams), text
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--cap", type=float, default=0.10)
    ap.add_argument("--max", type=int, default=12)
    ap.add_argument("--min-families", type=int, default=3)
    a = ap.parse_args()
    if not a.run_id.startswith("p3x_dev_"):
        raise SystemExit("refused: run id must start with p3x_dev_")
    from swm.llm import DEFAULT_LEDGER, LLMClient
    if not Path(os.environ.get("SWM_COST_LEDGER", "")).is_file() or DEFAULT_LEDGER != Path(os.environ["SWM_COST_LEDGER"]):
        raise SystemExit("refused: SWM_COST_LEDGER must name the track ledger file")
    root = Path(a.root)
    entries, ep_ref = load_entries(root)
    by_id = {e["id"]: e for e in entries}
    lines = "\n".join(f"[{e['id']}] ({e['kind']}; {', '.join(x.split('.', 1)[-1] for x in e['families']) or '-'}) "
                      f"{e['brief'][:260]}" for e in entries)
    llm = LLMClient("ds-flash", run_id=a.run_id, run_cap_usd=a.cap, thinking=False)
    res = llm.chat([{"role": "user", "content": PROMPT.format(n_tasks=len(set(ep_ref.values())), k=a.max,
                                                              m=a.min_families, entries=lines)}],
                   purpose="distill_principles", max_tokens=3000, json_mode=True)
    try:
        props = json.loads(res.text).get("principles", [])
    except json.JSONDecodeError:
        raise SystemExit("model did not return JSON; nothing written")
    kept, rejected = [], []
    for p in props[: a.max * 2]:
        why = valid(p, by_id, a.min_families) if isinstance(p, dict) else "shape"
        (rejected if why else kept).append({**(p if isinstance(p, dict) else {}), **({"rejected": why} if why else {})})
    kept = kept[: a.max]
    (root / "control").mkdir(exist_ok=True)
    (root / "control" / "principles.json").write_text(json.dumps(
        {"entries_considered": len(entries), "kept": kept, "rejected": rejected, "usage": res.usage.as_dict()}, indent=1))
    (root / "control" / "principles.md").write_text(
        "What earlier jobs in this workspace have shown (general; check against what you actually find):\n"
        + "\n".join(f"- {p['text']}" for p in kept) + "\n")
    print(json.dumps({"entries": len(entries), "proposed": len(props), "kept": len(kept),
                      "rejected": [r.get("rejected") for r in rejected], "cost_usd": round(res.usage.cost_usd, 4)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
