"""Command for the live test of descendants (swm2/v3cpu/descendants.py, R000039/F86).

  descendants.py seal LAWS KEY PUBLIC PRIVATE     CPU worker only
  descendants.py judge PUBLIC PRIVATE ANSWERS     losses from forecasts, then the report
  descendants.py rows ROWS.jsonl                  report on development rows with their own losses
  descendants.py inherit ROWS.jsonl MEMORY.json   memory against rule of improvement (inherit.py, R000040/F87); MEMORY: name -> list of canonical graph digests"""
import json
import sys

import transfer as TC
from swm2.v3cpu import descendants as DE, inherit as IH, pins

if __name__ == "__main__":
    receipt = pins.preflight()
    what, a = sys.argv[1], sys.argv[2:]
    if what == "seal":
        o = TC.seal(*a, make=DE.targets)
    elif what == "rows":
        o = {"status": "DEVELOPMENT, losses as handed over", "result": DE.judge([json.loads(l) for l in open(a[0])])}
    elif what == "inherit":
        o = {"status": "DEVELOPMENT, losses as handed over", "result": IH.judge([json.loads(l) for l in open(a[0])], {k: set(v) for k, v in json.load(open(a[1])).items()})}
    else:
        o = {"result": DE.judge(DE.losses(*(TC.read(f) for f in a[:3])))}
    print(json.dumps({"read_with": receipt, **o}, indent=1))
