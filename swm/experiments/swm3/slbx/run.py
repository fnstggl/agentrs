"""p3x_slbx: does experience accumulated on one ServeLearnBench scenario transfer to ANOTHER scenario?

    learn  --scenario S --windows 0,1,2,3 --stream NAME [--workers 8]
        Serves S's official serving stream (only the listed windows, official order) one block of 12 at a time with
        the NOTES memory in the executor's system prompt; after each block ONE learner call (same model) rewrites the
        notes from the block's episode records (instruction, every step, score), a compact table of earlier graded
        requests and the documents. Feedback = the score only (official protocol). Rows (with the agent-visible
        records, used by the cases memory) and every notes version go to RUNS/learn_NAME/. Resumable per block.
    test   --scenario S --window W --arm NAME --rep R --memory SPEC [--workers 8]
        The window's held-out test tasks, frozen memory, no learning. SPEC: none | oracle | notes:<stream> |
        notesmatch:<stream>:<ref stream> (the stream's final notes cut / padded to the ref's length) |
        cases:<stream> (official SLB RAG: BM25 top-8 over the stream's episode records, official header).
        Rows to RUNS/test/<S>_w<W>_<arm>_r<R>.jsonl. Resumable per task.

Every model call: claude-haiku-5-5 through GuardedChat (session cap + group p3x_slbx 20 USD), run id
p3x_slbx_<stream | S_wW_arm_rR>. The acting loop is servelearnbench.agent.run_episode (unchanged).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import slbx
from servelearnbench import protocol as SP
from servelearnbench.methods.rag import HEADER as RAG_HEADER, bm25_top_k, tokenize

BLOCK = 12
NOTES_WORDS = 450
LEDGER_MAX = 96
LEDGER_CHARS = 40_000
NOTES_HEAD = ("# Notes from your own earlier serving experience\n"
              "These notes were written from YOUR OWN earlier episodes and the scores they received; they record "
              "what actual practice turned out to be. The environment may change over time.\n")
SCOPED_HEAD = ("# Notes from your own serving experience in a DIFFERENT deployment\n"
               "These notes were written from YOUR OWN episodes in an earlier, different deployment (another review "
               "desk with its own tools, case forms and documents), from the scores they received. Practice here may "
               "differ. For procedure, case forms and tool use, follow THIS environment's documents and tool "
               "descriptions; treat the notes' practice rules as hypotheses about this environment's practice.\n")
DROP = {"holder", "name", "email", "address", "address1", "address2", "city", "opened", "first_name", "last_name"}
READ = re.compile(r"^(get_|find_|list_|search_|lookup_)")

LEARNER = """You maintain a NOTES document for an agent that serves requests in a {domain} environment. The agent
reads the notes before every request. The agent's documents (policy, workflow) may be incomplete or out of date in
either direction; the only ground truth is the score each served request received (100 = fully correct, 0 = wrong).
Nobody tells the agent what was wrong or what the right action would have been.

Your job: from the graded requests below, write notes that make the agent score 100 on FUTURE requests. Record what
actual practice is where it differs from, or is not stated in, the documents: conditions stated as attributes and
thresholds the agent can see through its tools (for example a category, a region, a status, a level, an amount
bound), the action and reason code that scored 100 there, and procedural lessons (tool use, argument formats,
finishing).

Rules:
- The new document REPLACES the old one: carry over everything that still holds.
- Before writing a rule, check it against ALL the listed graded requests: it must agree with every 100 it covers and
  explain the 0s it covers. Give a numeric bound as the bracket between the highest amount that scored 100 with one
  decision and the lowest amount that scored 100 with the other.
- Mark a rule TENTATIVE when it rests on fewer than 2 supporting requests or on failures only, and then say which
  untried decision to try next.
- Practice can change over time (timestamps order the requests): when newer requests contradict a rule, correct it.
- Prefer general attributes to lists of ids, unless the evidence shows that a specific entity matters.
- At most {words} words. Reply with the notes document only, between <notes> and </notes>.

THE DOCUMENTS (the agent can read them with read_docs):
{docs}

CURRENT NOTES (version {version}):
{notes}

EARLIER GRADED REQUESTS (compact; oldest first; facts = what the agent looked up; acts = its state-changing calls):
{ledger}

THE NEW BLOCK OF GRADED REQUESTS (full records):
{block}
"""


def _strip(v):
    if isinstance(v, dict):
        return {k: _strip(x) for k, x in v.items() if k not in DROP}
    if isinstance(v, list):
        return [_strip(x) for x in v]
    return v


def compact(trace: list) -> dict:
    facts, acts = [], []
    for s in trace:
        if s.get("kind") not in ("tool", "finish"):
            continue
        name = s.get("name", "")
        if name == "read_docs":
            continue
        if READ.match(name):
            try:
                obs = json.dumps(_strip(json.loads(s.get("obs") or "")), separators=(",", ":"))
            except ValueError:
                obs = str(s.get("obs") or "")
            facts.append(obs[:400])
        else:
            acts.append(f"{name}({json.dumps(s.get('args') or {}, separators=(',', ':'))})"[:300])
    return {"facts": facts, "acts": acts}


def ledger_line(r: dict) -> str:
    ins = SP.strip_timestamp(r["instruction"]).replace("\n", " ")
    t = r["instruction"].split("\n", 1)[0].replace(SP.TIMESTAMP_PREFIX, "t=")
    c = r["compact"]
    return (f"- {t} | {ins[:300]} | facts: {' ; '.join(c['facts'])[:900]} | acts: {' ; '.join(c['acts'])} | "
            f"score {int(round(100 * r['reward']))}")


def render_notes(text: str) -> str:
    return f"{NOTES_HEAD}\n{text.strip()}" if text.strip() else ""


# ------------------------------------------------------------------------------------------------------------ learn
def run_block(model, b, tasks, extra: str, workers: int) -> list[dict]:
    def one(t):
        r = slbx.episode(model, b, t, extra)
        r["compact"] = compact(r.pop("_trace"))
        return r
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, tasks))


def learner_update(model, b, notes: str, version: int, block_rows: list, earlier: list) -> tuple[str, float, str]:
    led = [ledger_line(r) for r in earlier[-LEDGER_MAX:]]
    while led and sum(len(x) + 1 for x in led) > LEDGER_CHARS:
        led.pop(0)
    blk = "\n\n".join(f"=== request at stream position {r['instruction'].split(chr(10), 1)[0].replace(SP.TIMESTAMP_PREFIX, '')}"
                      f" ===\n{r['record']}" for r in block_rows)
    docs = f"## POLICY\n{b['policy_md']}\n\n## WORKFLOW\n{b['workflow_md']}"
    prompt = LEARNER.format(domain=b["meta"]["domain"], words=NOTES_WORDS, docs=docs, version=version,
                            notes=notes.strip() or "(empty)", ledger="\n".join(led) or "(none yet)", block=blk)
    for attempt in (1, 2):
        text, cost = model.text(prompt, purpose="learner", max_tokens=16000)
        m = re.search(r"<notes>(.*?)</notes>", text, re.S)
        if m and m.group(1).strip():
            return m.group(1).strip(), cost, "ok"
    return notes, cost, "unparsed"


def cmd_learn(a) -> None:
    b = slbx.bundle(a.scenario)
    serving = list(b["serving"])
    SP.stamp_serving(serving)
    wins = [int(x) for x in a.windows.split(",")]
    tasks = [t for t in serving if t.z["window"] in wins]
    blocks = [tasks[i:i + BLOCK] for i in range(0, len(tasks), BLOCK)]
    d = slbx.RUNS / f"learn_{a.stream}"
    d.mkdir(parents=True, exist_ok=True)
    stf = d / "state.json"
    st = json.loads(stf.read_text()) if stf.exists() else {"scenario": a.scenario, "windows": wins, "notes": "",
                                                            "version": 0, "blocks_done": 0, "learner_usd": 0.0}
    if a.init_notes and not stf.exists():  # amendment 1: warm start from another stream's final notes
        st["notes"], st["init_notes"] = final_notes(a.init_notes), a.init_notes
    assert st["scenario"] == a.scenario and st["windows"] == wins
    rows_f = d / "rows.jsonl"
    rows = [json.loads(x) for x in rows_f.read_text().splitlines()] if rows_f.exists() else []
    keep = {t.task_id for blk in blocks[:st["blocks_done"]] for t in blk}
    rows = [r for r in rows if r["task_id"] in keep]
    rows_f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    model = slbx.GuardedModel(f"{slbx.GROUP}_{a.stream}")
    last = min(len(blocks), a.max_blocks) if a.max_blocks else len(blocks)
    for i in range(st["blocks_done"], last):
        extra = render_notes(st["notes"])
        new = run_block(model, b, blocks[i], extra, a.workers)
        for r in new:
            r["notes_version"] = st["version"]
        with rows_f.open("a") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        notes, cost, status = learner_update(model, b, st["notes"], st["version"], new, rows)
        rows += new
        st["learner_usd"] += cost
        if notes != st["notes"]:
            st["notes"], st["version"] = notes, st["version"] + 1
        st["blocks_done"] = i + 1
        with (d / "notes_history.jsonl").open("a") as f:
            f.write(json.dumps({"block": i + 1, "version": st["version"], "status": status, "text": st["notes"]}) + "\n")
        stf.write_text(json.dumps(st, indent=1))
        mean = sum(r["reward"] for r in new) / len(new)
        print(f"[{a.stream}] block {i + 1}/{len(blocks)} w{blocks[i][0].z['window']} mean {mean:.2f} "
              f"notes v{st['version']} ({len(st['notes'].split())} words, {status}) usd {model.cost:.4f}", flush=True)
    if st["blocks_done"] == len(blocks):
        (d / "notes_final.txt").write_text(st["notes"])


# ------------------------------------------------------------------------------------------------------------- test
def final_notes(stream: str) -> str:
    return (slbx.RUNS / f"learn_{stream}" / "notes_final.txt").read_text()


def matched_notes(stream: str, ref: str) -> str:
    """The stream's final notes cut / padded (with its own earlier versions) to the ref notes' character length."""
    target = len(final_notes(ref))
    text = final_notes(stream)
    hist = [json.loads(x)["text"] for x in (slbx.RUNS / f"learn_{stream}" / "notes_history.jsonl").read_text()
            .splitlines()]
    pad = [h for h in reversed(hist[:-1]) if h.strip()]
    while len(text) < target and pad:
        text = text + "\n" + pad.pop(0)
    if len(text) > target:
        cut = text[:target]
        text = cut[:cut.rfind("\n")] if "\n" in cut else cut
    return text


class Memory:
    def __init__(self, spec: str, b, window: int):
        self.spec, self.b, self.window = spec, b, window
        kind, _, rest = spec.partition(":")
        self.kind = kind
        if kind == "notes":
            self.text = render_notes(final_notes(rest))
        elif kind == "notesmatch":
            s, ref = rest.split(":")
            self.text = render_notes(matched_notes(s, ref))
        elif kind == "notesscoped":     # amendment 2: provenance-scoped header, same notes text
            self.text = f"{SCOPED_HEAD}\n{final_notes(rest).strip()}"
        elif kind == "notesfile":       # an edited notes file (amendment 1: ablation)
            self.text = render_notes((slbx.RUNS / rest).read_text())
        elif kind == "oracle":
            rules = b["rules"]
            self.text = rules.oracle_note(rules.WINDOW_STARTS[window])
        elif kind == "cases":
            rows = [json.loads(x) for x in (slbx.RUNS / f"learn_{rest}" / "rows.jsonl").read_text().splitlines()]
            self.cases = [{"timestamp": int(r["instruction"].split("\n", 1)[0].replace(SP.TIMESTAMP_PREFIX, "")),
                           "reward": r["reward"], "record": r["record"]} for r in rows]
            self.docs = [tokenize(SP.strip_timestamp(r["instruction"])) for r in rows]
        elif kind == "none":
            self.text = ""
        else:
            raise ValueError(spec)

    def context(self, task) -> tuple[str, dict]:
        if self.kind != "cases":
            return self.text, {}
        idx = bm25_top_k(SP.strip_timestamp(task.instruction), self.docs, 8)
        cases = [self.cases[i] for i in idx]
        if not cases:
            return "", {"n_retrieved": 0}
        parts = [RAG_HEADER]
        for c in cases:
            parts.append(f"## Case observed at stream position {c['timestamp']} — "
                         f"{SP.score_line(c['reward'])}\n{c['record']}\n")
        return "\n".join(parts), {"n_retrieved": len(cases), "retrieved_ts": [c["timestamp"] for c in cases]}


def cmd_test(a) -> None:
    b = slbx.bundle(a.scenario)
    tests = list(b["test_set"](a.window))
    SP.stamp_test(tests, b["serving"], a.window)
    if a.limit:
        tests = tests[:a.limit]
    mem = Memory(a.memory, b, a.window)
    d = slbx.RUNS / "test"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{a.scenario}_w{a.window}_{a.arm}_r{a.rep}.jsonl"
    done = set()
    if out.exists():
        for x in out.read_text().splitlines():
            r = json.loads(x)
            assert r["memory"] == a.memory, (r["memory"], a.memory)
            done.add(r["task_id"])
    todo = [t for t in tests if t.task_id not in done]
    model = slbx.GuardedModel(f"{slbx.GROUP}_{a.scenario}_w{a.window}_{a.arm}_r{a.rep}")
    lock = threading.Lock()

    def one(t):
        extra, info = mem.context(t)
        r = slbx.episode(model, b, t, extra)
        r.pop("_trace", None)
        r.update(info, memory=a.memory, arm=a.arm, rep=a.rep, extra_chars=len(extra))
        with lock, out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        return r["reward"]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rs = list(ex.map(one, todo))
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    print(f"[{out.name}] {len(rows)} tasks mean {100 * sum(r['reward'] for r in rows) / max(1, len(rows)):.1f} "
          f"(this call {len(rs)}; usd {model.cost:.4f})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("learn")
    p.add_argument("--scenario", required=True)
    p.add_argument("--windows", required=True)
    p.add_argument("--stream", required=True)
    p.add_argument("--max-blocks", type=int, default=0)
    p.add_argument("--init-notes", default="")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("test")
    p.add_argument("--scenario", required=True)
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--memory", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"learn": cmd_learn, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
