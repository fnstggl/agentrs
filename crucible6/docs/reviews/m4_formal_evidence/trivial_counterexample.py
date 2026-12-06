"""R2 review (M4 formal): a concrete statement that H's trivial prover classifies as NON-trivial at beta = 200
although the kernel accepts a proof of it costing 199 steps (found by trivial_audit.ParetoSaturation).

    cd crucible6 && PYTHONPATH=src python docs/reviews/m4_formal_evidence/trivial_counterexample.py
"""
from __future__ import annotations

from crucible6.formal import gen, kernel, provers
from crucible6.formal.kernel import Budget, Theorem
from crucible6.formal.registry import RegistryView

SEED, BETA = 9_970_019, 200
STMT = "|- ( o1 ( o0 b2 b2 ) ) = ( o1 ( o0 c1 ( o0 b1 b2 ) ) )"
PROOF = ("tc1 fb1 fb2 to0 to0 to1 fb2 fb2 to0 to1 fb2 fb2 to0 to1 tc1 fb1 fb2 to0 tc1 to1 fb2 tc1 tc1 to1 eqr0 hr0 "
         "hr1 eqs0")

G = gen.foundation(SEED)
fd = G.foundation
thm = Theorem(fd.hash, tuple(STMT.split()), (), (), tuple(PROOF.split()))
v = kernel.verify(fd, RegistryView(fd.hash, ()), thm, Budget(steps=BETA))
sat = provers.Saturation(fd, BETA)
print("foundation", SEED, fd.hash, "seed_used", G.seed_used)
print("kernel verdict within beta:", v.status, "steps", v.steps)
print("H Saturation(fd, 200): complete", sat.complete, "items", len(sat.items))
print("H find(stmt):", sat.find(thm.stmt))
print("H cheapest instance cost reported:", [c for c, _i, _s in sat.matches(thm.stmt)][:3])
print("true in M:", gen.model_holds(sat.g, G.model, thm.stmt))

# Part 2: "trivial" is measured in kernel steps of the whole statement, so an instance of a trivial schema with a
# big enough term is "non-trivial": F0 reflexivity x = x instantiated with x := ( f ( f ... ( f x ) ) ).
from crucible6.formal import f0  # noqa: E402

F0 = f0.load_f0()
sat0 = provers.Saturation(F0, 400)
for depth in (5, 20, 40):
    term = ["x"]
    for _ in range(depth):
        term = ["(", "f"] + term + [")"]
    stmt = tuple(["|-"] + term + ["="] + term)
    pf = tuple(["vx"] + ["tf"] * depth + ["ax-eqr"])
    vv = kernel.verify(F0, RegistryView(F0.hash, ()), Theorem(F0.hash, stmt, (), (), pf))
    print(f"F0 |- f^{depth}(x) = f^{depth}(x): kernel {vv.status} steps {vv.steps}; "
          f"trivial at 400: {sat0.find(stmt) is not None}")
