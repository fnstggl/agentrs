"""Matched counterexamples. Every type uses the same public schema."""
from dataclasses import replace
from .bench import circuit
from .pairs import details,twins


def alternatives(seed,hidden=False):
    a,b=twins(seed,hidden=hidden)
    _,groups,_=details(seed,hidden)
    g=a.goal
    def changed(x):
        return int(all(((x>>u)^(x>>v))&1 for i,(u,v) in enumerate(groups) if i!=g))
    def modify(delta):
        laws=list(a.laws)
        laws[g]^=delta
        return replace(a,laws=tuple(laws),initial=a.laws)
    joint=(a,modify(circuit(changed)))
    drift=(a,modify((1<<64)-1))
    # One different observation is sufficient for the two hypotheses.
    rows=a.rows[:-1]+(a.rows[-1]^(1<<groups[g][0]),)
    solved=tuple(replace(w,rows=rows) for w in (a,b))
    return (a,b),joint,drift,solved


def mixed(seed):
    """Three equally frequent regimes, each with both drivers.
    Direct has no added term. Joint and drift independently toggle their term
    with probability one half. All 12 cases share their initial observation.
    """
    (a,b),joint,drift,_=alternatives(seed)
    g=a.goal
    for pair in ((a,a),joint,drift):
        for w in pair:
            for base in (a,b):
                laws=list(w.laws)
                laws[g]^=a.laws[g]^base.laws[g]
                yield replace(w,laws=tuple(laws),initial=base.laws)
