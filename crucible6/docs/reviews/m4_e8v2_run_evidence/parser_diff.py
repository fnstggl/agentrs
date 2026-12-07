"""R2 review of E8/v2: the rev-3 linear oracle parser f0.parse_f0 against R2's exhaustive parse counter
(m4_formal_evidence/f0_semantics.parses) on random token strings and random well-formed wffs (F0 only)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m4_formal_evidence"))
import f0_semantics as S  # noqa: E402

from crucible6.formal import f0  # noqa: E402

TOK = ["(", ")", "->", "=", "0", "f", "g", "ph", "ps", "x", "y"]


def rand_wff(rng, d):
    if d == 0 or rng.random() < 0.3:
        return [rng.choice(["ph", "ps", "ch"])] if rng.random() < 0.5 else rand_term(rng, 1) + ["="] + rand_term(rng, 1)
    if rng.random() < 0.5:
        return ["("] + rand_wff(rng, d - 1) + ["->"] + rand_wff(rng, d - 1) + [")"]
    return rand_term(rng, d) + ["="] + rand_term(rng, d)


def rand_term(rng, d):
    r = rng.random()
    if d == 0 or r < 0.4:
        return [rng.choice(["x", "y", "0"])]
    if r < 0.7:
        return ["(", "f"] + rand_term(rng, d - 1) + [")"]
    return ["(", "g"] + rand_term(rng, d - 1) + rand_term(rng, d - 1) + [")"]


def main():
    rng = random.Random(20261207)
    disagree, n_ok, n = [], 0, 0
    for i in range(60000):
        toks = rand_wff(rng, rng.randint(0, 4)) if i % 2 else [rng.choice(TOK) for _ in range(rng.randint(1, 14))]
        if i % 3 == 0 and len(toks) > 2:            # perturb a well-formed string
            j = rng.randrange(len(toks))
            toks = toks[:j] + [rng.choice(TOK)] + toks[j + 1:]
        a = f0.parse_f0("wff", toks) is not None
        b = len(S.parses(tuple(toks), "wff", 0, len(toks), {})) == 1
        n += 1
        n_ok += a
        if a != b:
            disagree.append(" ".join(toks))
    out = {"cases": n, "parsed": n_ok, "disagreements": len(disagree), "examples": disagree[:10]}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
