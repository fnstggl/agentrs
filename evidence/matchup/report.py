"""Summarize the pre-training screen. Pair all comparisons by generator group."""
from collections import Counter
import base64
import json
import lzma
from pathlib import Path
from lab.graph import check
from rheology.report import inference
from .host import KINDS
from .question import BUYERS

ROOT=Path(__file__).parent


def read(h):
    p=ROOT/f'pilot-{h}.xz.b64'
    payload=lzma.decompress(base64.b64decode(p.read_bytes().strip(),validate=True))
    data=list(map(json.loads,payload.splitlines()))
    check([(r['group'],r['kind']) for r in data]==[(h,k) for k in KINDS])
    return data


def tally(data):
    cost=Counter()
    peak=Counter()
    tables={}
    pairs={}
    for row in data:
        cost.update(dict(cpu=row['cpu'],wall=row['wall']))
        peak|=Counter({a:row[a] for a in ['peak','child']})
        for stats in row['judge'].values():
            cost.update({f'judge_{k}':v for k,v in stats.items()})
        check(set(row['paths'])==set(BUYERS))
        for d in row['paths'].values():
            n=len(d['paid'])
            check(n==32)
            z=d['session']
            cost.update(dict(choices=n,plans=2*n,time_slots=n*10,binary_inputs=n*80,buy_cpu=z['cpu']))
            for log in z['log']:
                f=log['forecast']
                cost.update(dict(buy_preds=f['bills'],buy_ands=f.get('inverse',{}).get('mask_ands',0)))
            for k,m in d['solves'].items():
                cost.update(dict(controls_cpu=m['cpu'],solve_cpu=m['solve_cpu']))
                cost.update({'inverse_'+a:m['inverse'].get(a,0) for a in
                    ['mask_ands','tested_words','popcounts','design_preds','recounts']})
                info=m['controls']
                cost.update(dict(fixed=info['library']['count'],logit=info['logit']['steps']))
                for b in ('beam','random'):
                    cost.update({b+'_'+a:sum(v[a] for v in info[b]['levels']) for a in ('raw','unique')})
                for v in d['scores'][k].values():
                    peak |= Counter({q:v[q] for q in ['bytes','cells','nodes']})
    for k in KINDS:
        rows=[r for r in data if r['kind']==k]
        for b in BUYERS:
            paths=[r['paths'][b] for r in rows]
            check(len(paths)==8)
            for cap in ('16','32'):
                name='/'.join((k,b,cap))
                suffix='32' if cap=='32' else ''
                out=[d['scores'][cap] for d in paths]
                inv=[d['solves'][cap]['inverse'] for d in paths]
                cell=tables[name]=dict(support=[[d['direct'],d['delayed']] for d in inv],
                     old=sum(v['old'] for v in inv),votes=[d.get('vote_agreement') for d in inv],
                     medoid=[d.get('agreement') for d in inv],programs={})
                for method in out[0]:
                    check(all(set(p)==set(out[0]) for p in out))
                    scores=cell['programs'][method]={}
                    for tag in ('iid','equal'):
                        scores[tag]=[p[method][tag] for p in out]
                    copies=[]
                    for d,r in zip(paths,rows):
                        g=r['graph'] if method=='reference' else (
                            d['rebuilt'][method[:-2]] if method.endswith('32') else d['frozen'][method])
                        copies.append(sorted(g)==sorted(r['graph']))
                    scores['copies']=sum(copies)
                for tag in ('start','library'+suffix,'beam'+suffix,'logit'+suffix,'random'+suffix):
                    pairs[name+'/inverse-'+tag]=[
                        (z['inverse'+suffix]['iid']-z[tag]['iid'])/512 for z in out]
                if suffix:
                    pairs[name+'/rebuild-frozen']=[(z['inverse32']['iid']-z['inverse']['iid'])/512 for z in out]
                if b!='active':
                    pairs[name+'/active-buyer']=[(r['paths']['active']['scores'][cap]['inverse'+suffix]['iid']-
                              z['inverse'+suffix]['iid'])/512 for z,r in zip(out,rows)]
    return dict(cost=cost,maximum=peak,tables=tables,paired=inference(pairs))


if __name__=='__main__':
    print(json.dumps(tally([r for i in range(8) for r in read(i)]),sort_keys=True,separators=(',',':')))
