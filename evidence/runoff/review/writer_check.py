"""Independent proposal, selection, deployment and intervention audit."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
import numpy as np
import torch
from runoff.review import check_flows as f,check_panel as p
from runoff.review.practice_check import plan
if __package__:
    from . import writer_infer as net
else:
    import writer_infer as net

check=f.check
ROOT=Path(f.__file__).resolve().parents[1]
WRITERS=tuple(net.SNAPSHOTS)+('normal','solo')
CONTROLS=[['Keep',[],[]],['Local',[],[]]]


def panels(words):
    # Factor a dry solo or alternate into independent contributions from each link.
    block=np.zeros((3240,32))
    for edge in range(3200):
        e,v=divmod(edge,25)
        lag,k=divmod(e,64)
        src,dst=divmod(k,8)
        a,b=2+v//5,2+v%5
        if src==dst:
            continue
        block[edge,src+2]=38-6*lag-a-b
        block[edge,dst+2]=43-b
        for col,w in enumerate(words[10:],10):
            i,j=w[0]//18,w[1]//18
            if src in (i,j):
                block[edge,col]+=16-a-b-4*lag*(src==j)
            if dst in (i,j):
                block[edge,col]+=20-b
                if src in (i,j):
                    block[edge,col]+=b+3+(lag if src==i else -lag)
    for k in range(40):
        i,c=k//5,k%5+2
        block[3200+k,2+i]=43-c
        for col,w in enumerate(words[10:],10):
            if i in (w[0]//18,w[1]//18):
                block[3200+k,col]=20-c
    control=np.array([[2,2]+[48]*30,[0,0]+[39]*8+[32]*22],dtype=float)
    return block,control


def prefix(x,y,tag):
    if tag=='solo':
        return x[:10],y[:10]
    if tag=='drop8':
        return x[:24],y[:24]
    if tag=='repeat':
        ix=list(range(16))+[10+i%6 for i in range(16)]
        return [x[i] for i in ix],[y[i] for i in ix]
    return x,y


def decode(row):
    check(len(row)==4 and all(type(v) is int and 0<=v<3200 for v in row),'link index')
    lag=row[0]//1600
    cap=[None]*8
    pairs=[]
    for code in row:
        (e,t)=divmod(code,25)
        i,j=divmod(e%64,8)
        check(code//1600==lag and i!=j and cap[i] is None and cap[j] is None,'partition')
        cap[i]=2+t//5
        cap[j]=2+t%5
        pairs.append([i,j])
    check(pairs==sorted(pairs),'pair order')
    return [f.KINDS[lag+3],cap,pairs]


def candidates(tag,params,table,x,y,prop,total):
    u,v=prefix(x,y,tag)
    check(prop['prefix']==f.sha([u,v]),'evidence cutoff')
    check(len(prop['codes'])==len(set(map(tuple,prop['codes'])))==32,'distinct proposals')
    check(prop['score']==sorted(prop['score'],reverse=True) and len(prop['score'])==32,'beam scores')
    check(prop['timings']==64 and [(r['tested'],r['survived']) for r in prop['binding']]==
          [(14,14),(140,32),(192,32),(64,32)],'beam sizes')
    if params or tag=='normal':
        expected=net.replay(tag,params,u,v,table)
        check(f.canonical(expected)==f.canonical(prop),'neural proposal '+tag)
        total['independent_normal' if tag=='normal' else 'independent_forward']+=1
    if tag!='normal':
        check(len(prop['estimate'])==32 and len(bytes.fromhex(prop['state']))==32,'forecast receipt')
    total.update(proposals=32,bindings=14+140+192+64,timings=64)
    return list(map(decode,prop['codes']))


def error(z,y):
    """Evaluate residual vectors directly rather than expanding the square."""
    slopes=(z@y)/np.maximum(1.,(z*z).sum(axis=-1))
    slopes=np.where(slopes<0,-1.,1.)*np.abs(slopes).clip(.85,1.15)
    return ((y-slopes[...,None]*z)**2).sum(axis=-1)


def refine(codes,block,y):
    rows=np.asarray(codes,dtype=int).copy()
    z=block[rows].sum(axis=1)
    initial=error(z,y)
    for k in (0,1,2,3)*3:
        start=(rows[:,k]//25)*25
        slots=start[:,None]+np.arange(25)
        replaced=z-block[rows[:,k]]
        counts=replaced[:,None]+block[slots]
        best=np.argmin(error(counts,y),axis=1)
        rows[:,k]=start+best
        z=replaced+block[rows[:,k]]
    return initial,rows.tolist(),error(z,y)


def selected(record,block,base,y,total):
    prop,report=record['proposal'],record['selection']
    codes=prop['codes']
    values=np.asarray(y)
    ctr=error(base,values)
    orig,after,opt=refine(codes,block,values)
    check(after==report['after'],'conditional capacity sweep')
    check((opt<=orig+1e-8).all(),'profile improvement')
    for label,data in [('initial',orig),('final',opt),('control',ctr)]:
        check(np.max(np.abs(data-report[label]))<1e-8,'residual '+label)
    tested=32*(25*4*3+2)+2
    check(report['tested']==tested,'budget')
    total.update(tested=tested,polished_codes=len(after),assignments=12*32)
    chosen=dict(first=decode(codes[0]))
    for name,rows,cost in [('guard',codes,orig[:1]),('best',codes,orig),('tuned',after,opt)]:
        scores=np.concatenate([ctr,cost])
        index=int(scores.argmin())
        check(index==report['selections'][name],'winner '+name)
        total['equal_cost_'+name]+=int((np.abs(scores-scores.min())<1e-8).sum()>1)
        chosen[name]=CONTROLS[index] if index<2 else decode(rows[index-2])
    return chosen


def rewrites(m):
    law,c,edges=m
    if not edges:
        return dict(cut=m,sham=m,restored=m)
    (a,b),(u,v),*rest=edges
    check(a<u,'cut order')
    return dict(cut=[law,c,[[a,v],[u,b],*rest]],sham=[law,c,[[u,v],[a,b],*rest]],restored=m)


def writer(locked,weights,params,block,ctrl,table,x,y,total):
    check(locked['weights']==weights and set(locked['choices'])=={'16','32'},'weights')
    observations={}
    for h in ('16','32'):
        n=int(h)
        entry=locked['choices'][h]
        check(entry['prefix']==f.sha([x[:n],y[:n]]),'commitment')
        writers=WRITERS+(('repeat','drop8') if n==32 else ())
        check(set(entry['records'])==set(writers),'writers')
        models={}
        for tag in writers:
            evidence=entry['records'][tag]
            q=evidence['proposal']
            proposed=candidates(tag,params,table,x[:n],y[:n],q,total)
            chosen=selected(evidence,block[:3200,:n],ctrl[:,:n],y[:n],total)
            for k,v in chosen.items():
                models[tag+'_'+k]=v
                if tag=='live' and k in ('first','tuned'):
                    for op,s in rewrites(v).items():
                        models[tag+'_'+k+'_'+op]=s
            observations[h,tag]=(proposed,chosen,list(map(decode,evidence['selection']['after'])))
        check(models==entry['models'],'deployment or surgery')
    before=locked['choices']['16']['records']
    after=locked['choices']['32']['records']
    for tag in ('solo','normal'):
        check(before[tag]['proposal']['codes']==after[tag]['proposal']['codes'],'fixed proposal')
    check(before['solo']['proposal']==after['solo']['proposal'],'solo information')
    return observations


def earlier():
    _,paired=p.read(ROOT)
    path=ROOT/'pooled'
    import lzma,base64
    manifest=json.loads((path/'manifest.json').read_bytes())
    pieces=[]
    for j,digest in enumerate(manifest['pieces']):
        part=(path/f'{j}.xz.b64').read_bytes()
        check(f.sha(part)==digest,'base pooled archive')
        pieces.append(base64.b64decode(part))
    data=lzma.decompress(b''.join(pieces))
    check(f.sha(data)==manifest['sha'],'pooled digest')
    return paired,json.loads(data)


def load(directory,i,archive):
    g=83100+i//5 if i<80 else 82100+(i-80)//5
    key=[g,f.KINDS[i%5],'coverage']
    def read(phase):
        raw=(directory/f'{i:03}.{phase}').read_bytes()
        row=json.loads(raw)
        check(raw==f.canonical(row)+b'\n','encoding')
        return p.member({f'{i:03}.{phase}':row},i,key,phase)
    export,score,replay=map(read,('export','score','replay'))
    check(replay=={'identity':f.sha(export)},'recorded replay')
    if i<80:
        paid,cold,cold_grade,full_grade=map(read,('paid','local','cold','full'))
        full={h:read(h)['chosen'] for h in ('16','32')}
    else:
        old=15*((i-80)//5)+5+i%5
        paired,pooled=archive
        paid,cold,cold_grade=[p.member(paired,old,key,z) for z in ('buy','lock','grade')]
        full={h:p.member(pooled,old,key,h) for h in ('16','32')}
        full_grade=p.member(pooled,old,key,0)
    return key,paid,export,[(export['choices'],score),(cold,cold_grade),(full,full_grade)]


def add(summary,key,**values):
    summary['/'.join(key)].update(values)


def coverage(locks,truth,observed,sy,cohort,census,forecast):
    law,caps,edges=truth
    for (h,tag),(proposed,picked,polished) in observed.items():
        row=locks[h]['records'][tag]['proposal']
        key=[cohort,law,tag,h]
        values=dict(cases=1,proposed=32,unique=32,expansions=474,evaluated=9666,
                    disabled=int(not picked['tuned'][2]))
        if law in f.KINDS[3:]:
            def matches(model):
                return sum(edge in edges for edge in model[2]) if model[0]==law else 0
            best=max(map(matches,proposed))
            first=matches(picked['first'])
            tuned=matches(picked['tuned'])
            values.update(first=first,available=best,chosen=tuned,first_exact=int(first==4),
                          covered=int(best==4),selected=int(tuned==4),
                          lost=int(best==4 and tuned<4),absent=int(best<4),
                          actual=int(any(matches(m)==4 and m[1]==caps for m in proposed)),
                          polished=int(any(matches(m)==4 and m[1]==caps for m in polished)))
        if h=='16' and 'estimate' in row:
            values.update(unseen=16,error=sum((y-pred)**2 for y,pred in zip(sy[16:],row['estimate'][16:])))
        if tag in ('drop8','repeat','solo') and h=='32':
            full=locks['32']
            unaltered=full['records']['live']['proposal']
            values.update(logit_changes=int(unaltered['state']!=row['state']),
                          first_changes=int(unaltered['codes'][0]!=row['codes'][0]),
                          deployed_changes=int(full['sha']['live_tuned']!=full['sha'][tag+'_tuned']))
            cutoff={'solo':10,'repeat':16,'drop8':24}[tag]
            if law in f.KINDS[3:]:
                add(forecast,key,first_unavailable=cutoff,terms=32-cutoff,
                    loss=sum((z-v)**2 for z,v in zip(sy[cutoff:],row['estimate'][cutoff:])))
        add(census,key,**values)


def verify_grades(key,paid,groups,truth,gain,total,totals,rows):
    g,law,_=key
    x,y=paid['x'],paid['y']
    goals=f.goals(g)
    check(len(set(map(tuple,goals)))==128,'distinct future lines')
    mean=[f.trace(truth,w)[-1]*gain for w in goals]
    raw={}
    deployments=[]
    for j,(lock,receipt) in enumerate(groups):
        check(set(lock)==set(receipt['steps'])=={'16','32'} and f.sha(mean)==receipt['truth'],'target')
        for h in ('16','32'):
            n=int(h)
            tagged=receipt['steps'][h]
            models=lock[h]['models']
            check(set(models)==set(lock[h]['sha']) and set(tagged)==set(models)|{'oracle'},'arms')
            check(lock[h]['prefix']==f.sha([x[:n],y[:n]]),'paid prefix')
            if j==0:
                for op in ('live_first','live_tuned'):
                    linked=bool(models[op][2])
                    first,cut,sham,restored=[tagged[op+suffix] for suffix in ('','_cut','_sham','_restored')]
                    check(first==restored and first['counts']==sham['counts'] and
                          first['fits']==sham['fits'],'sham/restore')
                    check((first['sha']!=sham['sha'])==linked and (first['sha']!=cut['sha'])==linked,
                          'intervention byte differences')
                    total.update(cut_pairs=int(linked),uncut_controls=int(not linked),
                                 equal_cut_counts=int(linked and first['counts']==cut['counts']))
            elif j==1:
                check(set(models)==set(p.TAGS)|{'pooled'},'cold controls')
            elif j==2:
                check(set(models)=={'profile','posterior'},'full rivals')
            for tag,model in dict(models,oracle=f.topology(truth)).items():
                rec=tagged[tag]
                data=f.assemble(model)
                digest=f.sha(data)
                check(len(data)==rec['size'] and digest==rec['sha'],'serialized program')
                if tag!='oracle':
                    check(lock[h]['sha'][tag]==digest,'program lock')
                else:
                    check(rec==groups[0][1]['steps'][h]['oracle'],'oracle agreement')
                raw[digest]=(data,model)
                deployments.append((j,h,tag,model,rec))
    words=x+goals
    counts,trajectories=p.paths([m for _,m in raw.values()],words)
    live=np.arange(trajectories.shape[2])<np.asarray(list(map(len,words)))[:,None]
    features={}
    for i,(digest,(data,model)) in enumerate(raw.items()):
        check(np.array_equal(trajectories[i][live],p.machine(data,words)[live]),'physical execution')
        features[digest]=counts[i].tolist()
        total.update(distinct_case_graphs=1,all_ticks=int(live.sum()))
    for j,h,tag,model,rec in deployments:
        z=features[rec['sha']]
        check(rec['counts']==f.sha(z) and set(rec['fits'])==({'16','32'} if h=='16' else {'32'}),'count digests')
        if tag=='oracle':
            check(mean==[gain*t for t in z[32:]],'latent collector')
        total['graphs']+=1
        for size,fit in rec['fits'].items():
            p.grade_one(fit,z,y,int(size),gain,mean,total)
            if j and tag=='oracle':
                continue
            cohort='fresh' if g>=83100 else 'earlier'
            index=[cohort,law,tag,h,size]
            hits,err=fit['score']
            rows['/'.join(index)].append(hits)
            info=dict(hits=hits,absolute=err,solved=int(hits>=116),cases=1,bytes=rec['size'],
                      gain_error=abs(gain-fit['gain']))
            if law in f.KINDS[3:] and tag!='oracle':
                exact=int(law==model[0])
                overlap=sum(edge in truth[2] for edge in model[2])
                info.update(timing=exact,links=overlap,correct_link=exact*overlap,
                            complete=int(exact and overlap==4),perfect=int(exact and overlap==4 and model[1]==truth[1]),
                            same_capacity=sum(u==v for u,v in zip(model[1],truth[1])))
            add(totals,index,**info)
    for h in ('16','32'):
        z={tag:features[sha] for tag,sha in groups[1][0][h]['sha'].items()}
        p.selection(groups[1][0][h],z,x,y,int(h),total)
        opt=groups[2][0][h]
        best=int(np.argmin(opt['bill']['profile_sse']))
        champion=opt['bill']['profile_minima'][best]
        if champion[0]=='Flip':
            champion=CONTROLS[0]
        check(opt['models']['profile']==champion,'recorded profile choice')


def finish(totals,rows,census):
    for key,r in totals.items():
        if key.endswith('/16'):
            second=rows[key[:-2]+'32']
            first=rows[key]
            early=sum(z>=116 for z in first)
            late=sum(a<116 and b>=116 for a,b in zip(first,second))
            r['frozen_curve']=dict(first=early,later=late,censored=len(first)-early-late,
                                   capped=32*len(first)-16*early)
    report=json.loads((ROOT/'writer_results.json').read_bytes())
    check(rows==report['scores'],'all score sequences')
    check(totals==report['totals'],'all aggregate grades')
    check(census==report['survival'],'proposal coverage')
    return dict(scores=f.sha(rows),totals=f.sha(totals),survival=f.sha(census))


def review(directory,folder=None):
    weights,params=net.load(ROOT,folder)
    words=plan()
    block,ctrl=panels(words)
    table=torch.tensor(block,dtype=torch.float32)
    old=earlier()
    total=Counter()
    rows=defaultdict(list)
    census,totals,forecast=(defaultdict(Counter) for _ in range(3))
    for i in range(120):
        key,paid,export,groups=load(directory,i,old)
        check(paid['x']==words and len(paid['y'])==32,'fixed design')
        observations=writer(export,weights,params,block,ctrl,table,words,paid['y'],total)
        # Reveal the synthetic model to the audit only after reconstructing choices.
        p.tape(paid,key,total)
        truth,gain=f.draw(*key[:2])
        cohort='fresh' if i<80 else 'earlier'
        coverage(export['choices'],truth,observations,paid['y'],cohort,census,forecast)
        verify_grades(key,paid,groups,truth,gain,total,totals,rows)
        total[cohort]+=1
    hashes=finish(totals,rows,census)
    focus={}
    for key,stats in totals.items():
        bucket,law,arm,h,n=key.split('/')
        if bucket!='fresh' or law not in f.KINDS[3:]:
            continue
        if arm not in ('normal_first','start_first','cross_first','within_first','live_first','live_tuned',
                       'solo_tuned','live_first_cut','live_tuned_cut','pooled','profile','posterior'):
            continue
        zipped=[stats[v] for v in ('hits','timing','correct_link','complete','perfect')]
        focus.setdefault(law+'/'+arm,{})[h+'/'+n]=zipped
    return dict(weights=bool(params),summary=hashes,checks=total,focus=focus,
                masked_forecasts={k:[v['terms'],v['loss']] for k,v in forecast.items()})


if __name__=='__main__':
    print(f.canonical(review(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)).decode())
