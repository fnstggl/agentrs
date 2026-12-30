"""Preserve unresolved future distinctions in one bounded D01 graph.
Produces transitions only. No candidate, posterior or labels enter refit.
"""
from .graph import check
from .posterior import signature
from .refit import geometry


def freeze(candidates, meter, cap=32):
    """Smallest reachable machine preserving every candidate's output stream.

    A state is the tuple of current states of the distinct minimal machines.
    Distinct tuples differ in some minimal component, hence some suffix
    separates their output vectors. A cap miss declines the export.
    """
    check(type(cap) is int and 1<=cap<=4096 and 0<len(candidates)<=256)
    parts=sorted(set(signature(c) for c in candidates))
    states=[(0,)*len(parts)]
    ids={states[0]:0}
    rows=[]
    work=0
    for state in states:
        row=[]
        for a in range(4):
            nxt=tuple(p[s][a+1] for p,s in zip(parts,state))
            work+=len(parts)
            if nxt not in ids:
                if len(ids)==cap:
                    meter.add('deployment',proposals=1,rejected=1,simulations=work)
                    return None
                ids[nxt]=len(states)
                states.append(nxt)
            row.append(ids[nxt])
        rows.append(row)
    frozen=geometry(dict(graph=rows))
    meter.add('deployment',proposals=1,simulations=work,stored=len(frozen))
    return frozen
