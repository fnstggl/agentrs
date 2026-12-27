"""Prints and stores what ``confirm.report`` returns. confirm.py itself is bound by the manifest and stays as it was when the look was taken; its own printing stops at a numpy bool.
python confirm_report.py NAME"""
import json
import os
import sys

import confirm as V

name = sys.argv[1]
m = json.load(open(os.path.join(V.MANIFESTS, f"confirm_{name}.json")))
r = json.loads(json.dumps(V.report(json.load(open(f"{V.RUNS}/confirm_{name}.json")), m), default=lambda x: x.item()))
r["the reader is the frozen one"] = V.code()["confirm.py"] == m["files"]["confirm.py"]
print(json.dumps(r, indent=1))
json.dump(r, open(f"{V.RUNS}/verdict_confirm_{name}.json", "w"), indent=1)
