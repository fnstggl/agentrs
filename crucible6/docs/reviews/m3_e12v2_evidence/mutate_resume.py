#!/usr/bin/env python
"""Sensitivity (mutation) check for the E12/v2 review (c6/r11). Reviewer-written; NOT part of the procedure.

Question: if R2 resume restored one carry component WRONGLY, would the E12/v2 byte comparison notice? A resume bug in a
component that the comparison cannot see would let C2-C4 pass while resume is broken.

    python mutate_resume.py MUTATION <m3_pilot train arguments ...>

Runs `m3_pilot.main(["train", ...])` unchanged, except that m3_resume.carry_from_bytes is wrapped: after the correct
restore, every carry leaf whose path matches MUTATION is replaced by the same leaf of the freshly initialised template
carry (what a resume that forgot to restore that component would produce). MUTATION "none" changes nothing (control).
The wrapper lives outside crucible6/src and crucible6/scripts, so identity.json (code trees + dirty digest) is the
registered one. A line "MUTATION <name>: <n> leaves replaced, <m> actually different" goes to stderr.
"""
import sys

import numpy as np

MUT = sys.argv[1]
ARGS = sys.argv[2:]
MATCH = {
    "none": lambda k: False,
    "rollout_key": lambda k: k == "['key']",
    "group_rng": lambda k: k.endswith("['rng']"),
    "env_state": lambda k: k.startswith("['es']"),
    "recurrent_hidden": lambda k: k.startswith("['ls']['hidden']"),
    "opt_step_count": lambda k: k.endswith(".count"),
    "n_updates": lambda k: k.endswith("['n_updates']"),
    "obs": lambda k: k.startswith("['obs']"),
    "first_flags": lambda k: k == "['first']",
}[MUT]


def main():
    import jax
    import m3_pilot as MP
    import m3_resume as R
    orig = R.carry_from_bytes

    def wrapped(data, template):
        carry, hdr = orig(data, template)
        fc, treedef = jax.tree_util.tree_flatten_with_path(carry)
        ft, _ = jax.tree_util.tree_flatten_with_path(template)
        out, n, nd = [], 0, 0
        for (pc, xc), (pt, xt) in zip(fc, ft):
            k = jax.tree_util.keystr(pc)
            assert k == jax.tree_util.keystr(pt)
            if MATCH(k):
                a, b = np.asarray(jax.device_get(xc)), np.asarray(jax.device_get(xt))
                n += 1
                nd += 0 if np.array_equal(a, b) else 1
                out.append(b)
            else:
                out.append(xc)
        print(f"MUTATION {MUT}: {n} leaves replaced, {nd} actually different", file=sys.stderr, flush=True)
        return jax.tree_util.tree_unflatten(treedef, out), hdr

    R.carry_from_bytes = wrapped
    MP.main(ARGS)


if __name__ == "__main__":
    main()
