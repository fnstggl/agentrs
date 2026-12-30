"""Paired descriptive summary of the retired scoped screen. No promotion logic."""
import json
from collections import Counter
import numpy as np
from .route import HERE, require, commit_once
from .trial import ARMS, signature


def summarize(rows):
    require([(r['arm'],r['case']) for r in rows]==[(a,i) for a in ARMS for i in range(16)],
            'coverage/order')
    require({r['code'] for r in rows}=={signature()}, 'code')
    require(all(r['live_sha']==r['replay_sha'] and r['scores']['live']==r['scores']['replay']
                and r['units']==384 for r in rows),'replay/bill')
    boot = np.random.default_rng(211).integers(7,size=(20000,7))
    def diff(delta):
        d = delta.reshape(7,2).mean(1)*100/64
        if np.ptp(d) == 0:
            return [float(d.mean())]
        return [float(d.mean()), *np.percentile(d[boot].mean(1),[2.5,97.5]).tolist()]
    out = {}
    for a in ARMS:
        items = [r for r in rows if r['arm']==a]
        changed = items[2:]
        def points(key):
            return np.array([r['scores'][key] for r in changed])
        live = points('live')
        contrast = {}
        for k in ('full','full32','library','base','random','once','reopen','shared_first','cut'):
            if k in items[0]['scores']:
                contrast[k] = [diff(d) for d in (live-points(k)).T]
        curve = np.asarray([[r['curve'][str(j)] for j in (8,9,10,12,16,24,32)] for r in changed])
        out[a] = dict(correct=live.sum(0).tolist(),contrasts=contrast,
                      controls=[r['scores']['live'] for r in items[:2]],
                      points=curve.sum(0).tolist(), exact=(curve==64).sum(0).tolist(),
                      coverage={k:sum(r['provenance'][k] for r in changed)
                                for k in ('available','retained','chosen')})
    cost = {k:sum(r[k] for r in rows) for k in ('total_cpu','child_user','wall','units','bytes','log_bytes')}
    cost.update(peak_kib=max(r['peak'] for r in rows),
                live_cpu=sum(r['cpu'][0] for r in rows),replay_cpu=sum(r['cpu'][1] for r in rows))
    return dict(cost=cost,arms=out)


if __name__=='__main__':
    report = summarize(list(map(json.loads,(HERE/'panel.jsonl').read_text().splitlines())))
    commit_once(HERE/'scoped.json', (json.dumps(report,indent=1)+'\n').encode())
    for k,r in report['arms'].items():
        print(k,r['points'],r['controls'],r['coverage']['chosen'])
    print(report['cost'])
