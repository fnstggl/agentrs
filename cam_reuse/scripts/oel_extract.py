"""OEL experience extraction from real ServiceLab trajectories (per world, episodes in order, accumulating), with the
upstream textgame v4 extraction prompt, parser and truncation (cam_reuse.path_a.oel). The extractor is the frozen
initial model (adapter disabled), batched across worlds.

    python oel_extract.py --rounds DIR/rounds.jsonl --out experience.json [--prev experience.json]

Writes {world: experience text} plus experience_log.jsonl (every extractor input / raw output / parsed items, with
the episode it came from: the provenance of every item)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from cam_reuse.path_a import oel  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev", default="")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default="", help="only episodes of these features (train | comma list)")
    a = ap.parse_args()
    keep = None
    if a.features:
        from cam_reuse.envs.servicelab import TRAIN_FEATURES, TEST_FEATURES
        keep = set(TRAIN_FEATURES) if a.features == "train" else set(TEST_FEATURES) if a.features == "test" else set(a.features.split(","))
    eps = defaultdict(list)
    for p in a.rounds:
        for ln in open(p):
            r = json.loads(ln)
            if keep is None or r["feature"] in keep:
                eps[int(r["world"])].append(r)
    worlds = sorted(eps)
    exp = {int(k): v for k, v in json.load(open(a.prev)).items()} if a.prev else {w: "" for w in worlds}
    P = OrnithPolicy("cuda", thinking=a.thinking)
    log = open(Path(a.out).with_suffix(".log.jsonl"), "a")
    n = max(len(v) for v in eps.values())
    for i in range(n):
        batch = [(w, eps[w][i]) for w in worlds if i < len(eps[w])]
        prompts = []
        for w, r in batch:
            hist = oel.format_history([tuple(x) for x in r["rounds"]], r["final_feedback"])
            msg = [{"role": "user", "content": oel.extraction_prompt(hist, exp.get(w, ""))}]
            prompts.append(P.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=a.thinking))
        t0 = time.time()
        gens = P.generate(prompts, max_new_tokens=a.max_new_tokens, temperature=a.temperature, seed=a.seed + i,
                          logprobs=False)
        for (w, r), g in zip(batch, gens):
            text = P.tok.decode(g.token_ids, skip_special_tokens=True)
            items = oel.parse_experience(text)
            exp[w] = oel.accumulate(exp.get(w, ""), items, P.tok)
            log.write(json.dumps({"world": w, "episode_index": r["index"], "feature": r["feature"],
                                  "final_feedback": r["final_feedback"], "raw": text, "items": items}) + "\n")
        log.flush()
        print(f"[extract] episode {i}: {len(batch)} worlds, {time.time() - t0:.0f}s, items/world "
              f"{[exp[w].count(oel.MARKER) for w in worlds]}", flush=True)
    json.dump({str(w): exp[w] for w in worlds}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
