"""Reconstruct the search tree of every logged held-out instance (experimenter-only; free; no model calls).

One row per LOGICAL proposal (a reply, plus its forced continuation when there was one), joined to the calltable
outcomes. Adds what the calltable lacks: the wave index, the slot's conversation (linked by message prefixes, since
with 2 examples the five first messages are identical and the calltable's conv hash merges them), the number of
examples the learner held at call time (from the trace path), whether the first message carried an old program or a
WRONG-answer note. Output (numbers and family ordinals only) goes to $CARC_WORK/analysis/proposal_tree.jsonl, which
stays on the container disk.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

WORK = Path("/home/user/carc/runs")
ARMS = {"tA": "A", "tB": "B", "tBnr": "B_noR3", "tRexp": "R_exp", "tRgen": "R_gen", "tAx": "A_esc", "tBx": "B_esc"}


def h(x: str) -> str:
    return hashlib.sha1(x.encode()).hexdigest()


def main() -> None:
    ct = defaultdict(dict)
    for x in (WORK / "analysis" / "calltable.jsonl").read_text().splitlines():
        r = json.loads(x)
        ct[(r["run"], r["step"])][r["order"]] = r
    out = []
    runs = sorted(d.name for d in WORK.iterdir() if d.is_dir() and re.match(r"t[A-Za-z]+_r\d_p\d$", d.name))
    for run in runs:
        d = WORK / run
        recs = {json.loads(x)["step"]: json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()}
        trace = {json.loads(x)["step"]: json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines() if x.strip()}
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
        tagged = all("step" in (c.get("ctx") or {}) for c in calls)
        blocks: dict[int, list] = {}
        if tagged:
            for c in calls:
                blocks.setdefault(c["ctx"]["step"], []).append(c)
        else:
            i = 0
            for st in sorted(recs):
                r = recs[st]["resources"]
                n = int(r.get("llm_calls", 0) + r.get("strong_calls", 0))
                blocks[st], i = calls[i:i + n], i + n
        pre = re.match(r"(t[A-Za-z]+)_r(\d)", run)
        arm, rep = ARMS[pre.group(1)], int(pre.group(2))
        for st, blk in blocks.items():
            tr = trace[st]
            rows = ct.get((run, st), {})
            # waves from the path: number of jobs, examples held (buys before), wrong answers before
            waves, n_buy, n_wrong_sub, events = [], 0, 0, []
            for p in tr["path"]:
                if p in ("buy", "split_buy"):
                    n_buy += 1
                elif p.startswith("wave"):
                    waves.append({"jobs": int(re.match(r"wave(\d+)", p).group(1)), "n_buy": n_buy,
                                  "wrong_before": n_wrong_sub})
                elif p.startswith("submit:"):
                    n_wrong_sub += 1          # counted as 'submitted before'; correctness from submits below
            # logical proposals: non-forced, non-strong calls start one; forced calls attach to the last open one
            props = []
            strong = []
            for k, c in enumerate(blk):
                pur = c.get("purpose") or ""
                if pur.endswith("_strong"):
                    strong.append(k)
                    continue
                if pur.endswith("_forced"):
                    # attach to the proposal whose messages are a prefix
                    for p in reversed(props):
                        if json.dumps(p["messages"]) == json.dumps(c["messages"][:len(p["messages"])]):
                            p["final"] = k
                            p["forced"] = True
                            break
                    continue
                props.append({"first": k, "final": k, "forced": False, "messages": c["messages"]})
            # assign proposals to waves in order
            wi, used = 0, 0
            for p in props:
                while wi < len(waves) and used >= waves[wi]["jobs"]:
                    wi, used = wi + 1, 0
                p["wave"] = wi
                used += 1
            # conversation links
            key = {}
            for idx, p in enumerate(props):
                reply = (blk[p["final"]].get("reply") or "").strip() or "(no reply)"
                key[h(json.dumps(p["messages"]) + "\x00" + reply)] = idx
            for idx, p in enumerate(props):
                m = p["messages"]
                users = [x for x in m if x["role"] == "user"]
                p["round"] = len(users)
                p["parent"] = None
                if len(m) >= 3 and m[-2]["role"] == "assistant":
                    p["parent"] = key.get(h(json.dumps(m[:-2]) + "\x00" + m[-2]["content"]))
                first = users[0]["content"] if users else ""
                p["old_prog"] = "A program written earlier for this same rule" in first
                p["wrong_note"] = "have already been judged WRONG" in first
                p["shown_first"] = len(set(re.findall(r"Example (\d+) input", first)))
            # conversation id = root
            for idx, p in enumerate(props):
                r = idx
                while props[r]["parent"] is not None:
                    r = props[r]["parent"]
                p["conv"] = r
            subs = tr["submits"]
            for idx, p in enumerate(props):
                row = rows.get(p["final"])
                if row is None:
                    continue
                wv = waves[p["wave"]] if p["wave"] < len(waves) else {"n_buy": None, "wrong_before": None}
                o = {k_: row.get(k_) for k_ in ("arm", "run", "rep", "fam", "step", "solved", "n_pos", "n_pairs_known",
                                                "has_prog", "pair_exact", "right_output", "test_out_key",
                                                "test_valid", "consistent", "correct", "kn", "rel", "reading",
                                                "mech", "lines", "big_literals", "branches")}
                o.update(idx=idx, wave=p["wave"], n_held=wv["n_buy"], wrong_before=wv["wrong_before"],
                         round=p["round"], parent=p["parent"], conv=p["conv"], forced=p["forced"],
                         old_prog=p["old_prog"], wrong_note=p["wrong_note"], shown_first=p["shown_first"],
                         n_calls=1 + int(p["forced"]), n_waves=len(waves), n_strong=len(strong),
                         n_submits=len(subs), first_sub_correct=(subs[0]["correct"] if subs else None),
                         bought_final=tr["bought"])
                out.append(o)
    with (WORK / "analysis" / "proposal_tree.jsonl").open("w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(len(out), "proposals")


if __name__ == "__main__":
    main()
