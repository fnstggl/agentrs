"""Rebuild paired means independently and measure how often the practice belief distinguishes worlds."""
from audit_carry import read, analyze, verify, ROOT, ARMS, json, np
from statistics import mean
import copy

def main():
    data=read()
    s=json.loads((ROOT/'carry_results.json').read_text())
    assert analyze(data)==s
    cases=[json.loads(s) for s in (ROOT/'trace_carry.jsonl').read_text().splitlines()]
    assert [c['i'] for c in cases]==[h['i'] for h in sorted(data,key=lambda h:h['tests'][1][0]['live'][0]-h['tests'][1][1]['live'][0])[:2]]
    for c in cases:
        for j,q in enumerate(c['rows']):
            assert q['live']==data[c['i']-93500]['tests'][1][j]['live'][0]
    errors=[]
    for k in ARMS:
        for n in range(3):
            raw=mean(test[n][k][0] for h in data for test in h['tests'])
            gap=mean(test[n][k][0]-test[n]['live'][0] for h in data for test in h['tests'])
            errors.extend([abs(raw-s['all'][k]['mse'][n]),abs(gap-s['all'][k]['gain'][n]['gain'])])
    assert max(errors)<1e-12
    for i in range(6):
        d=copy.deepcopy(data)
        r=d[0]['tests'][0][0]
        if i==0:d[-1]=d[-2]
        if i==1:d[0]['trace'][1].pop()
        if i==2:r['live'][0]=-1
        if i==3:r['cell'][2]=18
        if i==4:r.pop('type')
        if i==5:r['replay'][1]=float('nan')
        try:verify(d)
        except AssertionError:continue
        raise ValueError(i)
    q=np.array([[z[-1]['curved'] for z in h['trace']] for h in data])
    out=dict(max_error=max(errors),mutants=6,
            above_half=(q>.5+1e-10).sum(0).tolist(),
            higher_than_straight=(q[:,1:]>q[:,0:1]+1e-10).sum(0).tolist(),
            unresolved=(abs(q-.5)<1e-10).sum(0).tolist())
    for j,k in enumerate(('straight','bend','ripple')):
        tests=[h['tests'][j] for h in data]
        out[k]={a:sum(s[1][a][0]<s[1]['live'][0] for s in tests) for a in ARMS[1:]}
    return out

if __name__=='__main__':
    print(json.dumps(main(),indent=1))
