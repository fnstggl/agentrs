"""Recalculate labels directly with Pillow. Do not import the search, fitter or VM."""
import json,sys
from pathlib import Path
from PIL import Image,ImageFilter
from itertools import product
import numpy as np

def truth(perm):
    result={key:[] for key in ('downsample','blur','smooth','stress','keep','invert')}
    for i in range(512):
        im=Image.new('L',(3,3))
        im.putdata([255*((i>>p)&1) for p in perm])
        for key,op in [('downsample',Image.Resampling.BILINEAR),('keep',Image.Resampling.BOX)]:
            result[key].append(int(im.resize((1,1),op).getpixel((0,0))>127))
        result['invert'].append(1-result['keep'][-1])
        for key,op in [('blur',ImageFilter.GaussianBlur(.8)),('smooth',ImageFilter.SMOOTH),
                       ('stress',ImageFilter.GaussianBlur(1.))]:
            result[key].append(int(im.filter(op).getpixel((1,1))>127))
    return result

def verify(h):
    t=truth(h['perm'])
    for name,d in h['jobs'].items():
        y=t[name]
        unseen=set(range(512))
        for a in ['live','blind','closed']:
            assert len(d[a])==len(dict(d[a]))==32
            assert d[a][:8]==d['live'][:8]
            for i,b in d[a]:
                assert b==y[i]
                unseen.discard(i)
        assert len(unseen)==d['denominator']
        for key,(raw,(w,flip,err)) in d['heads'].items():
            g=json.loads(raw)
            assert sum(g)==511 and len(g)==len(w) and sum(x.bit_count() for x in g)==9
            n=int(key[-2:])
            mode=key[:-2] if key[:-2] in ['blind','closed'] else 'live'
            rows=d[mode][:n] if not key.startswith('replay') else d['live'][:16]*(n//16)
            def predict(j):
                return int(sum(k*(2*(j&m).bit_count()-m.bit_count()) for m,k in zip(g,w))>=0)^flip
            assert sum(predict(i)!=b for i,b in rows)==err
            wrong={i for i,z in enumerate(y) if predict(i)!=z}
            assert [len(wrong&unseen),len(wrong)]==d['scores'][key]
            if key.startswith('live'):
                assert raw==d['chosen']
                assert d['scores'][key]==d['scores']['restored'+str(n)]
                wrong={i for i,z in enumerate(y) if predict(i&~1)!=z}
                assert [len(wrong&unseen),len(wrong)]==d['scores']['cut'+str(n)]
        assert d['scores']['live16']==d['scores']['restart16']==d['scores']['replay32']
        # Repeat the old-library agreement test with scalar count formulas.
        old=[]
        for g in [[511]]+h['memory']:
            for weights in product(range(1,6),repeat=len(g)):
                old.append(tuple(int(sum(k*(2*(j&m).bit_count()-m.bit_count()) for m,k in zip(g,weights))>=0)
                                 for j in range(512)))
        old=set(old)
        for i,(j,m,v,e,r,b) in enumerate(d['tape']):
            assert j==d['live'][i+8][0] and 0<=v<=m
            ok=[q for q in old if all(q[x]==(z^y[0]) for x,z in d['live'][:i+8])]
            assert len(ok)==r and sum(q[j] for q in ok)==b
            assert d['exposed'][i]==int(bool(ok) and all(q[j]!=(y[j]^y[0]) for q in ok) and
                                        (v>0 if y[j]^y[0] else m>v))

def evaluate(hist):
    index=np.random.default_rng(353).integers(len(hist),size=(20000,len(hist)))
    def ci(z):
        a=z.mean()
        l,u=np.quantile(z[index].mean(1),[.025,.975])
        return [float(round(100*x,4)) for x in [a,l,u]]
    data={}
    for name in [*hist[0]['jobs'],'primary']:
        names=[name] if name!='primary' else ['downsample','blur','smooth']
        groups=[[row['jobs'][q] for q in names] for row in hist]
        jobs=sum(groups,[])
        def series(k):
            return np.array([np.mean([1-j['scores'][k][0]/j['denominator'] for j in g]) for g in groups])
        quality={k:series(k) for k in jobs[0]['scores']}
        gaps={k:ci(quality['live'+k[-2:]]-s) for k,s in quality.items() if not k.startswith('live')}
        gaps['gain']=ci(quality['live32']-quality['live16'])
        data[name]=dict(n=len(jobs),quality={k:round(v.mean()*100,4) for k,v in quality.items()},
                       gaps=gaps,exact={k:sum(j['scores'][k][1]==0 for j in jobs) for k in quality},
                       coverage=sum(j['compatible'] for j in jobs),
                       crossed=sum(len(json.loads(j['chosen']))>2 for j in jobs),
                       first8_exposures=sum(any(j['exposed'][:8]) for j in jobs),
                       all_exposures=sum(any(j['exposed']) for j in jobs),
                       unavoidable=[sum(j['bound'][i] for j in jobs) for i in range(2)],
                       tests=sum(j['denominator'] for j in jobs))
    data['total']=dict(histories=len(hist),practice=sum(sum(map(len,h['practice'])) for h in hist),
                       recipients=sum(len(h['jobs']) for h in hist),
                       distinct_programs=sum(j['vm'] for h in hist for j in h['jobs'].values()),
                       cpu=np.sum([j['cpu'] for h in hist for j in h['jobs'].values()],axis=0).tolist(),
                       work=np.sum([j['units'] for h in hist for j in h['jobs'].values()],axis=0).tolist())
    return data

if __name__=='__main__':
    hist=[json.loads((Path(sys.argv[1])/f'{i}.json').read_text()) for i in range(69510,69526)]
    for i,h in enumerate(hist):
        assert h['seed']==69510+i
        verify(h)
    print(json.dumps(evaluate(hist),sort_keys=True,indent=2))
