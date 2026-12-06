"""R2 pre-registration review of E8/v2: e8cases.text_battery builds its index_* (and question) texts with
str.replace(" $.\\n", ...), which edits EVERY line ending in " $." - the $d and $e lines too. For a control theorem
with $d or $e lines the text is then refused for a syntax reason before the label index is ever parsed, and T11
only compares (status, reason), so the check passes without exercising index_length. Uses a 3-variable test
foundation (no seeds). Run with PYTHONPATH = the c6/h crucible6/src.
"""
from __future__ import annotations

import json

from crucible6.formal import e8cases, kernel
from crucible6.formal.kernel import Foundation, Theorem
from crucible6.formal.registry import RegistryView

DV_TEXT = b"""$c ( ) |- wff term P Q $.
$v x y z $.
vx $f term x $.
vy $f term y $.
vz $f term z $.
wp $a wff ( P x y ) $.
tq $a term ( Q x ) $.
${
$d x y $.
ax-d $a |- ( P x y ) $.
$}
"""

fd = Foundation(DV_TEXT)
plain = Theorem(fd.hash, ("|-", "(", "P", "x", "y", ")"), (), (("x", "y"),), ("vx", "vy", "ax-d"))
assert kernel.verify(fd, RegistryView(fd.hash, ()), plain).accepted
out = {}
for name, text, budget, exp, cap in e8cases.text_battery(fd, plain):
    if name.startswith(("index_", "question")):
        v = kernel.verify_text(fd, RegistryView(fd.hash, ()), text, budget)
        out[name] = [v.status, v.reason, v.detail]
print(json.dumps(out, indent=1))
