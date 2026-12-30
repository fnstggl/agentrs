import json
from .independent import unarchive
from pathlib import Path
def summary():
    rows=list(map(json.loads,Path('residual_lab/yoked.jsonl').read_text().splitlines()))
    assert [r['seed'] for r in rows]==list(range(16))
    compare=[v for v in unarchive('residual_lab/witness.xz.b64')[1:] if v['mode']=='live' and v['fee']==1 and v['seed'] is not None]
    out={}
    baseline=[r['result']['live']['live']['correct'] for r in rows]
    for arm in ('live','blind','first','impact','disagreement'):
        records=[r['result'][arm] for r in rows]
        assert all(len(r['trace'])==len(z['paid'])-8 for r,z in zip(records,compare,strict=True))
        scores=[r['live']['correct'] for r in records]
        out[arm]=dict(correct=sum(scores),goals=384,cold=sum(r['cold']['correct'] for r in records),
            same=sum(r['cold']==r['live'] for r in records),
            active_wins=sum(i>j for i,j in zip(baseline,scores)),active_losses=sum(i<j for i,j in zip(baseline,scores)),
            calls=sum(r['calls'] for r in records),rebuild=sum(r['cold_calls'] for r in records),
            paid=sum(len(r['trace'])+8 for r in records),symbols=sum(r['symbols'] for r in records))
    return out
if __name__=='__main__':print(json.dumps(summary(),indent=1))
