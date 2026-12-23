"""Logic functions as sets of input assignments. Atoms are the inputs x1..xn and nothing else; operations are not, and, or, xor.

Assignment k (0 <= k < 2^n) is object k; input xi is on in k if bit i - 1 of k is set.
"""
from __future__ import annotations

from functools import lru_cache

from .sets import Domain


@lru_cache(None)
def domain(n: int) -> Domain:
    size = 1 << n
    full = (1 << size) - 1
    atoms = {f"x{i + 1}": full // ((1 << (1 << i)) + 1) << (1 << i) for i in range(n)}
    return Domain(atoms, {"not": lambda s: full & ~s}, {"and": lambda s, t: s & t, "or": lambda s, t: s | t, "xor": lambda s, t: s ^ t},
                  {"and", "or", "xor"}, {"and": 1.0, "not": 1.0}, full, size)


def cube(n: int, bits: str) -> int:
    """Assignments covered by one input line of a PLA file ("01-..."; first character is x1)."""
    D = domain(n)
    s = D.FULL
    for i, b in enumerate(bits):
        if b == "1":
            s &= D.ATOMS[f"x{i + 1}"]
        elif b == "0":
            s &= ~D.ATOMS[f"x{i + 1}"]
        elif b not in "-2":
            raise ValueError(b)
    return s


def read_pla(text: str):
    """(number of inputs, [(on set, don't-care set) per output]). Types f, fd (default), fr and fdr as in Espresso."""
    n = o = None
    kind, on, dc, off = "fd", [], [], []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line[0] == ".":
            w = line.split()
            if w[0] == ".i":
                n = int(w[1])
            elif w[0] == ".o":
                o = int(w[1])
                on, dc, off = [0] * o, [0] * o, [0] * o
            elif w[0] == ".type":
                kind = w[1]
            elif w[0] in (".mv", ".symbolic", ".kiss"):
                raise ValueError("not a plain two-valued table")
            elif w[0] in (".e", ".end"):
                break
            continue
        t = "".join(line.split()).replace("|", "")
        if n is None or o is None or len(t) != n + o:
            raise ValueError("row length")
        s = cube(n, t[:n])
        for j, b in enumerate(t[n:]):
            if b in "14":
                on[j] |= s
            elif b in "-2" and "d" in kind:
                dc[j] |= s
            elif b == "0" and "r" in kind:
                off[j] |= s
    full = domain(n).FULL
    if "r" in kind and "d" not in kind:
        dc = [full & ~(a | b) for a, b in zip(on, off)]
    return n, [(a & ~d, d) for a, d in zip(on, dc)]


# ------------------------------------------------------------------------------------------------ circuits given as gates (BLIF)


def sampled(columns: list, n: int) -> Domain:
    """The same rule language for circuits with too many inputs for a full table: object k is the k-th of n input vectors."""
    full = (1 << n) - 1
    return Domain({f"x{i + 1}": c for i, c in enumerate(columns)}, {"not": lambda s: full & ~s},
                  {"and": lambda s, t: s & t, "or": lambda s, t: s | t, "xor": lambda s, t: s ^ t}, {"and", "or", "xor"}, {"and": 1.0, "not": 1.0}, full, n)


def read_blif(text: str) -> tuple:
    """(inputs, outputs, {signal: (fan-in names, rows, value of the rows)}) of a combinational model; don't-care parts (.exdc) are ignored."""
    ins, outs, gates, cur = [], [], {}, None
    for line in text.replace("\\\n", " ").splitlines():
        w = line.split("#")[0].split()
        if not w:
            continue
        if w[0][0] != ".":
            if cur is None:
                raise ValueError("row outside a gate")
            gates[cur][1].append(w[0] if len(w) == 2 else "")
            gates[cur][2].add(w[-1])
            continue
        if w[0] == ".inputs":
            ins += w[1:]
        elif w[0] == ".outputs":
            outs += w[1:]
        elif w[0] == ".names":
            cur = w[-1]
            gates[cur] = (w[1:-1], [], set())
        elif w[0] in (".latch", ".subckt", ".gate"):
            raise ValueError("not a plain combinational model")
        elif w[0] in (".end", ".exdc"):
            break
    if any(len(v[2]) > 1 for v in gates.values()):
        raise ValueError("mixed rows")
    return ins, outs, {k: (a, r, next(iter(v), "1")) for k, (a, r, v) in gates.items()}


def simulate(net: tuple, columns: list, full: int) -> list:
    """Output columns for the given input columns (bit k = input vector k)."""
    ins, outs, gates = net
    val = dict(zip(ins, columns))
    for root in outs:
        stack = [root]
        while stack:
            s = stack[-1]
            if s in val:
                stack.pop()
                continue
            fan, rows, on = gates[s]
            need = [f for f in fan if f not in val]
            if need:
                if len(stack) > len(gates) + 1:
                    raise ValueError("loop")
                stack += need
                continue
            v = 0
            for r in rows:
                t = full
                for f, b in zip(fan, r):
                    if b == "1":
                        t &= val[f]
                    elif b == "0":
                        t &= ~val[f]
                v |= t
            val[s] = v if on == "1" else full & ~v
            stack.pop()
    return [val[s] for s in outs]
