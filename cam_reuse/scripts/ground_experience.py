"""Grounding of extracted experience (CAM Reuse research code, not upstream): every ``- EXPERIENCE ITEM:`` is checked
by the frozen model against the raw environment records it was extracted from (the verbatim action -> response
lines of the world's episodes) and labelled SUPPORTED (directly implied by the records), CONTRADICTED (a record says
otherwise) or UNVERIFIED (a strategy or a guess the records neither show nor refute).

Output experience variants: ``grounded`` = SUPPORTED + UNVERIFIED items, with UNVERIFIED ones prefixed
"(unverified)"; CONTRADICTED items are dropped. The labels and the judge's raw answers are logged per item.

    python ground_experience.py --experience experience.json --raw experience_raw.json --out experience_grounded.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from cam_reuse.path_a import oel  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402

JUDGE = """You are checking a claimed lesson against the complete records of what an environment actually returned.

RECORDS (verbatim environment responses; the only ground truth):
{records}

CLAIMED LESSON:
{item}

Does the lesson contain any factual statement about this environment (a prerequisite, a compatible or incompatible
variant, a requirement of an objective) that a record above contradicts? Is every factual statement it makes about
this environment directly shown by the records? General advice with no factual claim is UNVERIFIED.

Answer with exactly one word on the last line: SUPPORTED, CONTRADICTED or UNVERIFIED."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experience", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    a = ap.parse_args()
    exp = json.load(open(a.experience))
    raw = json.load(open(a.raw))
    P = OrnithPolicy("cuda", thinking=False)
    log = open(Path(a.out).with_suffix(".log.jsonl"), "w")
    jobs = []
    for w, text in exp.items():
        for item in [l for l in text.split("\n") if l.strip().startswith(oel.MARKER)]:
            jobs.append((w, item))
    labels = {}
    for i in range(0, len(jobs), 8):
        batch = jobs[i:i + 8]
        prompts = [P.tok.apply_chat_template([{"role": "user", "content": JUDGE.format(records=raw[w], item=it)}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for w, it in batch]
        gens = P.generate(prompts, max_new_tokens=a.max_new_tokens, temperature=0.0, logprobs=False)
        for (w, it), g in zip(batch, gens):
            ans = P.tok.decode(g.token_ids, skip_special_tokens=True)
            m = re.findall(r"\b(SUPPORTED|CONTRADICTED|UNVERIFIED)\b", ans)
            lab = m[-1] if m else "UNVERIFIED"
            labels[(w, it)] = lab
            log.write(json.dumps({"world": w, "item": it, "label": lab, "judge": ans[-600:]}) + "\n")
        print(f"[ground] {min(i + 8, len(jobs))}/{len(jobs)}", flush=True)
    out = {}
    stats = {}
    for w, text in exp.items():
        keep = []
        for item in [l for l in text.split("\n") if l.strip().startswith(oel.MARKER)]:
            lab = labels[(w, item)]
            stats[lab] = stats.get(lab, 0) + 1
            if lab == "SUPPORTED":
                keep.append(item)
            elif lab == "UNVERIFIED":
                keep.append(item.replace(oel.MARKER, oel.MARKER + " (unverified)", 1))
        out[w] = "\n".join(keep)
    json.dump(out, open(a.out, "w"), indent=1)
    print("[ground] labels", stats, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
