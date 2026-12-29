"""Read the full counterfactual table, group by history and check calibration."""
import json,statistics as st
from pathlib import Path


def review():
    def load(name):
        return [json.loads(l) for f in sorted(Path(__file__).parent.glob(name+'_?.jsonl')) for l in f.read_text().splitlines()]
    cases,actions=load('consequence'),load('imagined')
    assert [x['i'] for x in cases]==[x['i'] for x in actions]==list(range(16))
    records=[]
    for x,y in zip(cases,actions):
        assert len(x['rows'])==len(y['rows'])==4
        for r,a in zip(x['rows'],y['rows']):
            assert len(a['forecast'])==len(r['loss'])==48
            best=max(range(48),key=a['forecast'].__getitem__)
            assert best==a['picks']['gain']
            assert abs(a['actual']-r['loss'][best])<2e-5
            ref=r['controls']['variance']
            assert ref==a['picks']['variance']
            records.append(dict(delta=r['loss'][ref]-r['loss'][best],
                                expected=max(a['forecast']),gain=r['before']-r['loss'][best],
                                expected_ref=a['forecast'][ref],actual_ref=r['before']-r['loss'][ref],
                                oracle=r['before']-min(r['loss']),lost=r['loss'][best]>r['before'],
                                rank=a['rank']['gain'],move=a['rank']['movement']))
    def stats(rows):
        return {k:st.mean(q[k] for q in rows) for k in rows[0]}|dict(count=len(rows))
    d=[st.mean(r['delta'] for r in records[j:j+4]) for j in range(0,64,4)]
    ranked=sorted(records,key=lambda r:r['expected'])
    return dict(totals=stats(records),low=stats(ranked[:32]),high=stats(ranked[32:]),
                positive_forecast=sum(q['expected']>0 for q in records),
                positive_but_worse=sum(q['expected']>0 and q['lost'] for q in records),
                negative_rank=sum(q['rank']<0 for q in records),
                wins=sum(x>0 for x in d),without_best=st.mean(sorted(d)[:-1]),
                without_worst=st.mean(sorted(d)[1:]))


if __name__=='__main__':
    print(json.dumps(review(),indent=1))
