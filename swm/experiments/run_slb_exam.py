"""Run the banking_l1 / banking_l2 world-model exam (swm/src/swm/eval/slb_exam.py) on memories saved by ServeLearnBench runs.

  PYTHONPATH=swm/src /home/user/swm_ext/venvs/servelearn/bin/python swm/experiments/run_slb_exam.py \
      --runs slb_b1_swm_s0 slb_b1_notesc_s0 --baselines none oracle --model ds-flash --cap 0.3

For each run and window, the memory is the exact text the run injected on that window's test set. Answers come from
one examinee model (the same for every memory) in batches; grading uses the hidden policy (evaluation only).
Results: results/exam/<label>__<model>.json and a printed summary.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from servelearnbench.scenarios import get_bundle

from swm.eval import slb_exam as X
from swm.llm import LLMClient, extract_json

ROOT = Path(__file__).resolve().parents[1]


def window_memories(run: str, bundle) -> dict[int, str]:
    log = ROOT / "results" / "slb" / run / "memory" / "learning_log.jsonl"
    lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    ctx = [x.get("context_text", "") for x in lines if isinstance(x.get("block"), int)]  # skip error lines
    per_w: dict[int, int] = defaultdict(int)
    for t in bundle["serving"]:
        per_w[t.z["window"]] += 1
    out, c = {}, 0
    for w in sorted(per_w):
        c += -(-per_w[w] // 12)
        if c <= len(ctx):
            out[w] = ctx[c - 1]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--baselines", nargs="*", default=["none", "oracle"])
    p.add_argument("--model", default="ds-flash")
    p.add_argument("--thinking", default="enabled")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--cap", type=float, default=0.3)
    p.add_argument("--max-tokens", type=int, default=8000,
                   help="examinee budget (reasoning + answer) per batch call. 8000 (default) is what every exam before "
                        "14:35 UTC used; some of those calls spent it all and left a batch unanswered (LEDGER 14:35). "
                        "A non-default value is added to the result file name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scenario", default="banking_l1", choices=["banking_l1", "banking_l2"])
    a = p.parse_args()

    bundle = get_bundle(a.scenario, fresh=True)
    docs = X.docs_text(bundle)
    qs = X.build_exam(seed=a.seed, scenario=a.scenario)
    by_w: dict[int, list] = defaultdict(list)
    for q in qs:
        by_w[q.window].append(q)
    llm = LLMClient(a.model, run_id=f"exam_{a.scenario}_{a.model}", run_cap_usd=None,
                    thinking=(a.thinking == "enabled"), effort="high")
    out_dir = ROOT / "results" / "exam"
    out_dir.mkdir(parents=True, exist_ok=True)

    subjects: list[tuple[str, dict[int, str]]] = []
    for b in a.baselines:
        if b == "none":
            subjects.append(("none", {w: "" for w in by_w}))
        elif b == "oracle":
            subjects.append(("oracle", {w: X.oracle_memory(w, a.scenario) for w in by_w}))
    for r in a.runs:
        subjects.append((r, window_memories(r, bundle)))

    spent0 = 0.0
    for label, mems in subjects:
        # banking_l1 keeps its original file names; other scenarios are prefixed
        mt = "" if a.max_tokens == 8000 else f"__mt{a.max_tokens}"
        path = out_dir / (f"{label}__{a.model}{mt}.json" if a.scenario == "banking_l1" else
                          f"{a.scenario}__{label}__{a.model}{mt}.json")
        if path.exists():
            print(f"skip {label} (exists)")
            continue
        answers: dict[str, str] = {}
        cost = 0.0
        for w, wq in sorted(by_w.items()):
            if w not in mems:
                continue
            for i in range(0, len(wq), a.batch):
                chunk = wq[i:i + a.batch]
                prompt = X.exam_prompt(chunk, docs, mems[w], scenario=a.scenario)
                res = llm.chat([{"role": "user", "content": prompt}], purpose="exam", max_tokens=a.max_tokens,
                               json_mode=True, meta={"subject": label, "window": w})
                cost += res.usage.cost_usd
                try:
                    ans = (extract_json(res.text) or {}).get("answers", {})
                except ValueError:
                    ans = {}
                answers.update({k: v for k, v in ans.items() if isinstance(k, str)})
                spent0 += res.usage.cost_usd
                if spent0 > a.cap:
                    raise SystemExit(f"exam cap reached (${spent0:.3f})")
        graded = X.grade([q for q in qs if q.window in mems], answers)
        asked = [q for q in qs if q.window in mems]
        unanswered = sum(1 for q in asked if not answers.get(q.qid))  # graded as wrong; reported so it is visible
        graded.update({"subject": label, "scenario": a.scenario, "model": a.model, "cost_usd": cost,
                       "max_tokens": a.max_tokens, "unanswered": unanswered,
                       "memory_chars": {w: len(m) for w, m in mems.items()}})
        path.write_text(X.json_dump(graded))
        s = graded["summary"]
        print(f"{label:<28} all {s['all']} adapt {s['adapt']} general {s['general']} | txn {s['txn']} limit {s['limit']} "
              f"transfer {s['transfer']} | " + " ".join(f"w{w}:{s[f'w{w}']['adapt']}" for w in sorted(mems))
              + f"  unanswered {unanswered}/{len(asked)}  ${cost:.4f}", flush=True)


if __name__ == "__main__":
    main()
