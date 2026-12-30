"""Reproduce all deterministic preflight fields without touching recorded timings."""
import json
from lab.graph import check
from .trial import ROOT,SHAPES,run,cold


def fields(case):
    case.pop('peak')
    for rec in [case['smoke'],case['control'],*case['methods'].values()]:
        rec.pop('cpu')
    return case


if __name__=='__main__':
    cases=json.loads((ROOT/'trial.json').read_bytes())
    cold.prepare()
    for shape,recorded in zip(SHAPES,cases,strict=True):
        check(fields(run(*shape))==fields(recorded))
        print(*shape,'match',flush=True)
