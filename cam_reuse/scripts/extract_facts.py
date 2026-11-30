"""Mechanism-fact extraction (CAM Reuse research code, not upstream): the frozen model compresses a world's raw
environment records into the facts they directly show about that environment's mechanisms (compatible / rejected
variants, documented prerequisites, which components an objective's acceptance check counted), one ``- FACT:`` line
each, with no generalisation. The alternative to OEL's "generally useful lessons" for a persistent environment, where
the knowledge that transfers between objectives is mechanism-specific.

    python extract_facts.py --raw experience_raw.json --out experience_facts.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402

PROMPT = """Below are the complete records of earlier attempts in one software environment (the action taken and the
environment's verbatim response).

{records}

List every fact about THIS environment's mechanisms that the records directly show, one per line, each line starting
with "- FACT:". Cover: which implementation variant of each component installed successfully, which variants were
rejected as incompatible, which prerequisites each component's documentation lists, and which components each
objective's acceptance check counted (the "k of 2 tests pass" readings). State only what a record shows; do not
give advice and do not generalise."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    a = ap.parse_args()
    raw = json.load(open(a.raw))
    P = OrnithPolicy("cuda", thinking=False)
    ws = sorted(raw, key=int)
    prompts = [P.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(records=raw[w])}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for w in ws]
    gens = P.generate(prompts, max_new_tokens=a.max_new_tokens, temperature=0.0, logprobs=False)
    out = {}
    with open(Path(a.out).with_suffix(".log.jsonl"), "w") as log:
        for w, g in zip(ws, gens):
            text = P.tok.decode(g.token_ids, skip_special_tokens=True)
            facts = [l.strip() for l in text.split("\n") if l.strip().startswith("- FACT:")]
            out[w] = "Facts observed in this environment (from earlier attempts):\n" + "\n".join(facts)
            log.write(json.dumps({"world": w, "raw": text, "n_facts": len(facts)}) + "\n")
    json.dump(out, open(a.out, "w"), indent=1)
    print({w: v.count("- FACT:") for w, v in out.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
