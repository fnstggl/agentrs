"""Insert analyze.py tables into ../PROPOSAL.md between <!-- BEGIN x --> / <!-- END x --> markers (idempotent)."""
import io
import os
import re
import sys
from contextlib import redirect_stdout

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import analyze  # noqa: E402

P = os.path.join(_HERE, "..", "PROPOSAL.md")
s = open(P).read()
for sec in ["drift", "facts", "persist", "nines", "saturation", "general", "growth"]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        getattr(analyze, sec)()
    block = f"<!-- BEGIN {sec} -->\n{buf.getvalue().strip()}\n<!-- END {sec} -->"
    if f"<<TABLE:{sec}>>" in s:
        s = s.replace(f"<<TABLE:{sec}>>", block)
    else:
        s = re.sub(rf"<!-- BEGIN {sec} -->.*?<!-- END {sec} -->", lambda m: block, s, flags=re.S)
open(P, "w").write(s)
print("filled")
