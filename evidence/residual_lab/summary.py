"""Report separately for both changed strata, with no selection."""
from .practice import read,load
from .infer import Generator
from .factor import symbol,compile_vm
from .certificate import signature
from interlock.host import Device
from lab.interlock import compile_vm as reference
from collections import Counter
from pathlib import Path
import json

def report():
    groups=range(20,28)
    buyers=('original','blind','information')
    kinds=('latch','reset','keep','relabel')
    tasks=[]
    control={(v['h'],v['k'],v['s']):v['output']['score']['neutral'] for v in
             map(json.loads,Path('residual_lab/neutral.jsonl').read_text().splitlines())}
    assert len(control)==64
    old=json.loads('['+','.join(Path('residual_lab/lessons.jsonl').read_text().splitlines())+']')
    assert len(old)==9 and all(v['proof']['equivalent'] and v['labels']==3216 for v in old)
    expected={tuple(key) for key in [(h,b,k,s) for h in groups for b in buyers for k in kinds for s in (0,1)]}
    for h in groups:
        bank=load(h)
        past=Generator(bank)
        r=read('audit'+str(h))
        assert len(r)==24
        for q in r:
            expected.remove((q['group'],q['buyer'],q['kind'],q['side']))
            host=Device(h,q['kind'],q['side'])
            known=set(bank.counts)
            code=tuple(q['code']) if q['code'] else None
            assert q['new']==bool(code and code not in known)
            if q['kind'] in kinds[:2]:
                ref=signature(reference(host.reference()))
                if q['correct_language']:
                    assert code and symbol(code,q['binding'])==ref and q['new']
                # Independently check absence of the actual target function
                # among entire recovered circuits, with every rebinding.
                a,b,c,d,p,t,u=host.reference()
                plain=(6,202,6) if q['kind']=='latch' else (8,6,6)
                assert plain not in known
                assert symbol(plain,(a,b,c,d))==ref
            for n,v in q['outputs'].items():
                out=v['outputs']
                assert out['joined']==out['restore']==out['reorder']
                assert out['joined'][1:3]==out['sham'][1:3]
                assert out['joined'][0]==q['outputs']['16']['outputs']['joined'][0]
                y=sum(host.answer(w)<<i for i,w in enumerate(host.test()))
                for key,a in out.items():assert v['score'][key]==128-(a[2]^y).bit_count()
            receiver=Device(h,q['kind'],q['side'],True)
            y=sum(receiver.answer(w)<<i for i,w in enumerate(receiver.test()))
            for key,a in q['reuse']['fits']['outputs'].items():
                assert q['reuse']['fits']['score'][key]==128-(a[2]^y).bit_count()
            if q['buyer']=='information':
                assert all(e['info']==e['chosen'] for e in q['log'])
            tasks.append(q)
    assert not expected
    def totals(rows):
        def score(f):
            return {k:sum(f(r)[k] for r in rows) for k in f(rows[0])}
        def cap(n):
            return score(lambda r:r['outputs'][str(n)]['score'])
        return dict(devices=len(rows),decisions=128*len(rows),new=sum(r['new'] for r in rows),
                    equivalent=sum(r['correct_language'] for r in rows),locked=cap(16),refit=cap(32),
                    transfer=score(lambda r:dict(r['reuse']['fits']['score'],neutral=control[r['group'],r['kind'],r['side']])),
                    selected_different=sum(r['outputs']['16']['outputs']['joined'][2]!=r['outputs']['16']['outputs']['engineered'][2] for r in rows),
                    family_deltas=[sum(r['outputs']['16']['score']['joined']-r['outputs']['16']['score']['whole']
                              for r in rows if r['group']==h) for h in groups])
    effort=[json.load(open(f'residual_lab/{h}.log')) for h in groups]
    work=dict(practice=sum(r['labels'] for r in old[1:]),missed=sum(len(r['failed']) for r in old[1:]),
              training_with_checks=sum(r['cpu_with_check'] for r in old[1:]),
              parent_cpu=sum(v['parent'] for v in effort),child_cpu=sum(v['child'] for v in effort),
              maxrss=max(v['maxrss'] for v in effort),
              max_forecasts=max(r['acquisition']+r['counts']['joined']['forecasts'] for r in tasks))
    details={b:{k:totals([r for r in tasks if r['buyer']==b and (r['kind']==k or
             (k=='both' and r['kind'] in kinds[:2]))]) for k in (*kinds,'both')} for b in buyers}
    return dict(work=work,results=details,status='HOLD: reordered pooled induction duplicates every locked output. Exposed development only.')
if __name__=='__main__':print(json.dumps(report(),indent=1))
