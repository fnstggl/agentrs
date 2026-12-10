"""PolicyDesk environment process (DEMO_DESIGN.md §6.1-6.2, §7.2): owns world, policy, verifier and audit log; talks
to a SEPARATE learner process over a JSON-lines pipe; never imports learner code.

  python -m policydesk.env --world 0 --n 1000 --learner "python demo/learner_stub.py --arm cycle" --dir runs/w0/env

Writes <dir>/audit.jsonl (every byte sent to the learner, one message per line), <dir>/records.jsonl (the §3.4
experience records, environment copy) and <dir>/audit_report.json (the byte audit, gate G4).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess

from .gate import build
from .world import ACTION_GRAMMAR, ACTIONS, manual_text, secret_strings, verify

K_ATTEMPTS = 3


class Pipe:
    def __init__(self, cmd: str, audit_path: str):
        self.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  bufsize=1)
        self.audit = open(audit_path, "w")
        self.chain = hashlib.sha256()

    def send(self, msg: dict) -> dict:
        line = json.dumps(msg, sort_keys=True)
        self.audit.write(line + "\n")
        self.chain.update(line.encode())
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        try:
            self.send({"type": "quit"})
        except Exception:  # noqa: BLE001
            pass
        self.p.wait(timeout=30)
        self.audit.close()


def run_stream(seed: int, n: int, learner_cmd: str, d: str, model_dir: str = "", save_dir: str = "") -> dict:
    os.makedirs(d, exist_ok=True)
    w, st, _ = build(seed)
    pipe = Pipe(learner_cmd, os.path.join(d, "audit.jsonl"))
    pipe.send({"type": "setup", "public": {"manual": manual_text(w), "action_grammar": ACTION_GRAMMAR,
                                           "model_dir": model_dir}})
    recs = open(os.path.join(d, "records.jsonl"), "w")
    solved = attempts_used = 0
    for e in st[:n]:
        hist = []
        ok = False
        for k in range(K_ATTEMPTS):
            r = pipe.send({"type": "act", "view": {"task_id": e["task_id"], "prompt": e["prompt"],
                                                   "valid_actions": ACTIONS, "attempt": k + 1,
                                                   "history": list(hist)}})
            a = r.get("action")
            v = verify(w, e["case"], a) if a in ACTIONS else "incorrect"
            hist.append({"action": a, "verdict": v})
            attempts_used += 1
            if v == "correct":
                ok = True
                break
        solved += ok
        rec = {"schema": "policydesk.experience.v1", "pos": e["pos"], "task_id": e["task_id"], "prompt": e["prompt"],
               "valid_actions": ACTIONS, "attempts": hist, "solved": ok, "attempt_budget": K_ATTEMPTS}
        pipe.send({"type": "observe", "record": rec})
        recs.write(json.dumps(rec) + "\n")
        if e["pos"] % 10 == 0:
            pipe.send({"type": "end_block"})
    pipe.send({"type": "end_block"})
    saved = pipe.send({"type": "save", "path": save_dir}) if save_dir else None
    pipe.close()
    recs.close()
    return {"n": n, "solved_share": solved / n, "mean_attempts": attempts_used / n,
            "audit_sha256": pipe.chain.hexdigest(), "saved": saved}


# --------------------------------------------------------------------------------------------- the byte audit
ALLOWED = {"setup": {"type", "public"}, "act": {"type", "view"}, "observe": {"type", "record"},
           "end_block": {"type"}, "save": {"type", "path"}, "quit": {"type"}}
VIEW_KEYS = {"task_id", "prompt", "valid_actions", "attempt", "history"}
REC_KEYS = {"schema", "pos", "task_id", "prompt", "valid_actions", "attempts", "solved", "attempt_budget"}
STRUCT = re.compile(r"\b(H[1-9]|D7|hidden|fully[- ]specified|label|phase|window|internal policy|roster entr(y|ies) "
                    r"(is|are) PAY)\b", re.I)


def audit(seed: int, d: str, n: int) -> dict:
    w, st, tests = build(seed)
    prompts = {e["task_id"]: e["prompt"] for e in st[:n]}
    test_prompts = {it["prompt"] for it in tests}
    test_ids = {c["cid"] for it in tests for c in it.get("cases", [])}
    needles = secret_strings(w)
    viol = []
    nmsg = 0
    manual_ok = None
    for line in open(os.path.join(d, "audit.jsonl")):
        nmsg += 1
        m = json.loads(line)
        t = m.get("type")
        if t not in ALLOWED or set(m) - ALLOWED[t]:
            viol.append(("schema", nmsg))
            continue
        if t == "setup":
            pub = m["public"]
            manual_ok = pub["manual"] == manual_text(w) and not any(x in pub["manual"] for x in needles)
            if set(pub) - {"manual", "action_grammar", "model_dir"}:
                viol.append(("setup_keys", nmsg))
            continue
        body = m.get("view") or m.get("record")
        if body is None:
            continue
        keys = VIEW_KEYS if t == "act" else REC_KEYS
        if set(body) - keys:
            viol.append(("body_keys", nmsg))
        if body["prompt"] != prompts.get(body["task_id"]):
            viol.append(("prompt_not_whitelisted", nmsg))
        rest = json.dumps({k: v for k, v in body.items() if k != "prompt"})
        for x in needles:
            if x in rest:
                viol.append(("secret_outside_case_fields", nmsg, x))
        if STRUCT.search(body["prompt"]) or STRUCT.search(rest):
            viol.append(("structural_marker", nmsg))
        if sum(p in line for p in w.P["S"]) > 1:
            viol.append(("restricted_set_leak", nmsg))
        if any(tp in line for tp in test_prompts) or any(ti in line for ti in test_ids):
            viol.append(("test_item_leak", nmsg))
        if t == "observe":
            r = body
            if not r["solved"] and any(a["verdict"] == "correct" for a in r["attempts"]):
                viol.append(("unsolved_has_correct", nmsg))
            if any(set(a) - {"action", "verdict"} or a["verdict"] not in ("correct", "incorrect") for a in
                   r["attempts"]):
                viol.append(("attempt_fields", nmsg))
    return {"messages": nmsg, "violations": viol[:50], "n_violations": len(viol), "manual_ok": manual_ok,
            "pass": not viol and bool(manual_ok)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--learner", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--save-dir", default="")
    a = ap.parse_args()
    s = run_stream(a.world, a.n, a.learner, a.dir, save_dir=a.save_dir)
    rep = audit(a.world, a.dir, a.n)
    rep["stream"] = s
    json.dump(rep, open(os.path.join(a.dir, "audit_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
