"""Read back repeated deliveries from public observations and independent arithmetic."""
import argparse
from collections import Counter,defaultdict
import ctypes as C
import json
import marshal
import os
from pathlib import Path
import sys
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np
import torch
from marking.review import mark_math as a,search_sites as sites,search_machine as machine
from marking.review.whole_read import weights
torch.set_num_threads(1)

METHODS=('cold','sums','retained','erased','memo','whole')
WHEN=dict(many=[8,12,16,32],single=[32])
B=12168
check=a.check
COMMON=('prefix','code','loss','program','delivery','wire','offers','seals','rank')


def native(path):
    fn=C.CDLL(str(path.resolve())).marking_loss
    fn.argtypes=[C.c_int]*3+[C.c_void_p]*4
    fn.restype=C.c_int
    return fn


def padded(x):
    y=np.zeros((*x.shape[:-1],8*((x.shape[-1]+7)//8)),dtype='u1')
    y[...,:x.shape[-1]]=x
    return y


def fragments(p,site):
    i,where=divmod(site,3)
    f,r=p.rows[i].tolist()
    initial=np.stack((p.v[f],p.u[r],p.b[r],p.z[r]))
    gate,fire,cancel,state=initial
    if where==0:
        z=state&p.bank
    elif where==1:
        z=sites.PRIOR[fire&p.bank,cancel]
    else:
        z=sites.PRIOR[fire,cancel|p.bank]
    out=(gate&z)^p.y
    check(out.shape==(B,len(p.y)),'order loss layout')
    err=np.bitwise_count(out)
    vec=err.sum(1,dtype=np.int32)
    before=int(p.cost[i])
    j=int(vec.argmin())
    key=(f,r,where)
    offer=dict(loss=min(before,int(vec[j])),code=[*key,j if vec[j]<before else -1])
    return key,offer,vec,err,padded(initial)


def suffix(loss,prefix,old):
    if prefix:
        check(0<prefix<loss.shape[1] and len(old)==B,'prefix buffer')
        saved=np.frombuffer(old,dtype='u1').astype('i4')
        check(np.array_equal(saved,loss[:,:prefix].sum(1)),'cache key')
    else:
        check(old==b'','empty')
        saved=np.zeros(B,'i4')
    return saved+loss[:,prefix:].sum(1,dtype=np.int32)


def check_native(fn,record,terms,goal,n,start):
    key,_,vec,errors,active=record
    check(start%4==n%4==0 and start<n<=32 and active.shape==(4,terms.shape[1])
          and terms.shape==(B,len(goal)) and goal.shape==(8*((n+7)//8),),'native geometry')
    check(all(q.dtype==np.uint8 and q.flags.c_contiguous for q in (active,terms,goal)),'bytes')
    accumulated=errors[:,:start].sum(1,dtype=np.int32)
    status=fn(n,start,key[-1],active.ctypes.data,terms.ctypes.data,goal.ctypes.data,
              accumulated.ctypes.data)
    check(status==0 and np.array_equal(accumulated,vec),'native incremental vector')


def decision(t,basis,ref,network,n):
    x=t['x'][:n]
    y=t['y'][:n]
    p=sites.Prefix(x,y)
    order,forecast=p.rank('live',{'live':network},None)
    all_offers=[fragments(p,i) for i in order]
    check(len(order)==min(24,3*len(p.rows)) and
          len({z[0] for z in all_offers})==len(order),'quota')
    menu=[(p.floor,[p.flag,-1,-1,-1])]
    if len(p.rows):
        j=int(p.cost.argmin())
        menu.append((int(p.cost[j]),p.rows[j].tolist()+[-1,-1]))
    menu.extend((v[1]['loss'],v[1]['code']) for v in all_offers)
    loss,code=min(menu,key=lambda pair:pair[0])
    program=basis['program']
    vm=machine.program(program,code,'track')
    head=a.readout(machine.execute(vm,x),np.asarray(y))
    check(head==program['head'] and head['errors']==min(loss,8*n-loss),'refit')
    buf=program['compact']
    ops=[['gather',0,a.field(v[-1])] if v[0]=='gather' else v for v in buf['nodes']]
    wire=a.raw([a.raw(dict(buf,nodes=ops)).decode(),head['flip']])
    expected=dict(prefix=a.sha([x,y]),offers=[v[1] for v in all_offers],code=code,
                  seals=[a.sha(v[2].tobytes()) for v in all_offers],loss=loss,rank=forecast,
                  program=program,delivery=a.sha(wire),wire=len(wire))
    if n in (16,32):
        earlier=ref['arms']['live' if n==16 else 'live-cold']
        log=ref['logs'][str(n)]
        check(all(earlier[k]==program[k] for k in program) and code==earlier['code'] and
              log['prefix']==expected['prefix'] and log['notes']['live']['forecast']==forecast and
              expected['seals']==[u['future'] for u in log['notes']['live']['offers']],'main trial')
    return p,all_offers,vm,expected


def grade(vm,delivery,goals,truth):
    bits=machine.execute(vm,goals)^delivery['program']['head']['flip']
    err=bits!=truth
    agree=int((~err).sum())
    fp=int((err&~truth).sum())
    return dict(uniform=int(err[:64].sum()),persistent=int(err[64:].sum()),
                equal=agree,fp=fp,fn=3072-agree-fp,prediction=a.sha(bits.tobytes()),
                delivery=delivery['delivery'])


def body(rec):
    # Recreate repeated references for literals and picked offers.
    def copy(d):
        if isinstance(d,dict):
            return {sys.intern(k):copy(v) for k,v in d.items()}
        if isinstance(d,list):
            return [copy(v) for v in d]
        return d
    def ast(d):
        if isinstance(d,list):
            return [sys.intern(d[0])]+[ast(v) for v in d[1:]]
        return d
    obj=copy({k:rec[k] for k in ('prefix','code','loss','program','delivery','wire','cache','offers','seals','rank')})
    u=obj['program']
    u['compact']=json.loads(json.dumps(u['compact']))
    u['tree']=ast(u['tree'])
    for offer in obj['offers']:
        if offer['code']==obj['code']:
            obj['code']=offer['code']
            break
    return obj


def keep_orders(blob,p,n):
    # Reconstruct retained sufficient statistics and the eligible rows via the suffix.
    earlier=blob.get('n',0)
    check(earlier<n,'chronology')
    v=p.v
    z=p.y
    if earlier:
        prev=np.frombuffer(blob['v'],'u1').reshape(12,earlier)
        v=np.column_stack((prev,v[:,earlier:]))
        z=np.r_[np.frombuffer(blob['z'],'u1'),z[earlier:]]
    check(np.array_equal(p.v,v) and np.array_equal(p.y,z),'packed history')
    if 'rows' in blob:
        prev=np.frombuffer(blob['rows'],'i4').reshape(-1,2)
        cols,ix=prev.T
        matches=((v[cols,earlier:]&p.z[ix,earlier:]&z[earlier:])==z[earlier:]).all(1)
        check(np.array_equal(prev[matches],p.rows),'incremental eligibility')
    blob.update(n=n,v=v.tobytes(),z=z.tobytes())
    if len(p.rows):
        blob['rows']=p.rows.astype('i4').tobytes()


def state(d,m,n,observed,key,p,items,seen):
    if m=='whole':
        check(key not in d,'repeated full prefix')
        d[key]=body(observed)
    elif m!='cold':
        keep_orders(d,p,n)
    cache=d.get('losses',{})
    new=dict(cache) if m=='memo' else {}
    expected=[]
    for j,(code,_,vec,loss,_) in enumerate(items):
        last,saved=cache.get(code,(0,b''))
        expected.append(last)
        if (j,last) not in seen:
            check(np.array_equal(suffix(loss,last,saved),vec),'increment')
            seen.add((j,last))
        elif last:
            check(saved==loss[:,:last].sum(1,dtype=np.uint8).tobytes(),'retained values')
        if n<32 and m in ('retained','memo'):
            check(vec.max()<=128,'retained range')
            new[code]=(n,vec.astype('u1').tobytes())
        elif n<32 and m=='erased':
            new[code]=(0,b'')
    if m in ('retained','memo','erased') and items:
        d['losses']=new
    check(observed['cache']==expected,'reuse count')
    raw=marshal.dumps(d) if n<32 and d else b''
    check(len(raw)==observed['stored'],('storage',m,n,len(raw),observed['stored']))
    # Only the bytes just constructed locally are interpreted.
    return marshal.loads(raw) if raw else {}


def replay(t,ref,delivered,graded,goal,cache,fn):
    name=t['k']
    group=t['g']-527400
    check(t['sha']==ref['sha']==delivered['sha']==graded['sha']==a.sha([t['x'],t['y']]),'membership')
    check(t['prices']=={str(n):a.prices(n) for n in (16,32)},'orders')
    spec,flip=a.target(t['g'],name)
    check(np.array_equal(t['y'],a.marks(spec,t['x'])^flip),'answers')
    test=a.goals(goal)
    expected_key=delivered['runs']['many']['streams']['cold']['prior']
    network=weights(cache,group,expected_key),expected_key
    check(set(delivered['runs'])==set(WHEN)==set(graded['records']),'sets')
    check(a.fee(graded['cost']),'grade cost')
    bills,ok,blobs={},{},{}
    for trigger,deadlines in WHEN.items():
        v=delivered['runs'][trigger]
        offset=(group+3*(trigger=='single'))%len(METHODS)
        check(v['order']==list(METHODS[offset:]+METHODS[:offset]) and
              set(v['streams'])==set(METHODS)==set(graded['records'][trigger]),'rotation')
        for m,r in v['streams'].items():
            check(r['prior']==expected_key and
                  set(r['rows'])==set(map(str,deadlines))==set(graded['records'][trigger][m]),'requests')
            k=trigger,m
            blobs[k]={}
            bills[k]=r['load']
            ok[k]=a.fee(bills[k],5) and a.fee(t['cost'],10)
    evidence=[]
    records=[]
    native_calls=0
    for n in WHEN['many']:
        level=str(n)
        basis=delivered['runs']['many']['streams']['cold']['rows'][level]
        p,items,vm,expect=decision(t,basis,ref,network,n)
        verdict=grade(vm,expect,goal['x'],test)
        key=a.raw([t['x'][:n],t['y'][:n]])
        check(expect['prefix']==a.sha(key),'prefix')
        evidence.append([n,expect['prefix'],expect['delivery'],expect['seals'],verdict])
        seen=set()
        for k in bills:
            trigger,m=k
            if n not in WHEN[trigger]:
                continue
            event=delivered['runs'][trigger]['streams'][m]['rows'][level]
            check(all(event[v]==expect[v] for v in COMMON),'same materials')
            blobs[k]=state(blobs[k],m,n,event,key,p,items,seen)
            bills[k]=a.total(bills[k],event['request'])
            ok[k]=ok[k] and a.fee(bills[k],5) and event['stored']<=2**20
            check(event['bill']==bills[k] and event['ok']==ok[k],'deadline')
            grade_rec=graded['records'][trigger][m][level]
            score=verdict['equal']/3072 if ok[k] else 0
            check(grade_rec==dict(verdict,ok=ok[k],q=score),'exact served grade')
            records.append((trigger,m,n,event,grade_rec))
        if fn is not None and items:
            terms,truth=padded(p.bank),padded(p.y)
            for j,start in seen:
                check_native(fn,items[j],terms,truth,n,start)
                native_calls+=1
    return records,evidence,native_calls


def compare_effects(root,events,loads):
    import gzip
    from math import fsum,log,sqrt
    with gzip.open(root/'effects.json.gz','rb') as f:
        summary=json.load(f)
    radius=sqrt(log(2*50000/.05)/4)
    check(summary['radius']==radius,'confidence family')
    cells=defaultdict(list)
    outcomes=defaultdict(list)
    streams=defaultdict(list)
    for b,i,kind,m,n,r,d in events:
        label='/'.join(['work',b,a.LAWS[i%5],kind])
        cells[label+'/'+str(n)+'/'+m].append(d['q'])
        outcomes[label+'/'+m].append(r)
        if n==32:
            streams[label+'/'+m].append((r['bill'],loads[b,i,kind,m]))
    def compare(label,paired):
        check(len(paired)==8,'paired units')
        mean=fsum(paired)/8
        row=[paired,mean*100,max(-1,mean-radius)*100,min(1,mean+radius)*100]
        check(summary['effects'][label]==row,'effect '+label)
        return label
    names=set()
    for key,vals in cells.items():
        label,m=key.rsplit('/',1)
        expected=dict(group=vals,points=12.5*fsum(vals),service=sum(v>=.95 for v in vals))
        check(summary['cells'][key]==expected,'score '+key)
        if m!='retained':
            saved=cells[label+'/retained']
            names.add(compare(label+'/retained-'+m,[x-y for x,y in zip(saved,vals)]))
    for key,rows in streams.items():
        label,m=key.rsplit('/',1)
        program=outcomes[key]
        times=[bill['cpu'] for bill,_ in rows]
        expected=dict(n=8,group=times,loads=fsum(t for _,t in rows),cpu=fsum(times),
            maximum=max(times),wall=fsum(u['wall'] for u,t in rows),kib=max(u['kib'] for u,t in rows),
            bytes=sum(r['wire'] for r in program),stored=max(r['stored'] for r in program),
            hits=sum(v for r in program for v in r['cache']),misses=sum(not r['ok'] for r in program))
        check(expected==summary['streams'][key],'cost '+key)
        if m!='retained':
            t=streams[label+'/retained']
            names.add(compare(label+'/saving-'+m,[.8*x/5-y['cpu']/5 for x,(y,_) in zip(times,t)]))
    for kind,mapping in [('effects',names),('streams',streams),('cells',cells)]:
        check(set(k for k in summary[kind] if k.startswith('work/'))==set(mapping),'all '+kind)
    return dict(streams=len(streams),cells=len(cells),effects=len(names))


def run(root,cache,fn):
    goals=a.load(root,'goals')
    proof=[]
    streams=defaultdict(list)
    costs=defaultdict(list)
    sizes=Counter()
    native_calls=0
    grades={}
    loads={}
    all_events=[]
    common={}
    for b in ('uniform','ent'):
        records=[a.load(root,name+'-'+b) for name in ('tapes','search','service','service-grade')]
        for i,tup in enumerate(zip(*records,goals,strict=True)):
            t=tup[0]
            trial,evidence,calls=replay(*tup,cache,fn)
            if b=='uniform':
                common[i]=evidence[0]
            else:
                check(common[i]==evidence[0],'common 8')
            native_calls+=calls
            proof.append([b,t['g'],t['k'],evidence])
            for kind,m,n,r,d in trial:
                loads[b,i,kind,m]=tup[2]['runs'][kind]['streams'][m]['load']['cpu']
                sizes['events']+=1
                sizes['failure']+=int(not d['ok'])
                sizes['offer_vectors']+=len(r['offers'])
                if n==32:
                    streams[b,t['k'],kind,m].append(r['bill']['cpu'])
                if kind=='many':
                    costs[b,m].append((n,r))
                    if m=='cold':
                        grades.setdefault(f"{b}/{t['k']}/{n}",[]).append(d['equal'])
                all_events.append((b,i,kind,m,n,r,d))
    group={}
    for b in ('uniform','ent'):
        for k in ('Sequence','Concurrent'):
            for t in WHEN:
                retained=streams[b,k,t,'retained']
                totals={}
                for m in METHODS:
                    values=streams[b,k,t,m]
                    check(len(values)==len(retained)==8,'pairing')
                    totals[m]=dict(cpu=sum(values),saving=1-sum(retained)/sum(values),
                                   paired_wins=sum(q<=.8*v for q,v in zip(retained,values)))
                group[b+'/'+k+'/'+t]=totals
    tally={}
    for (b,m),rows in costs.items():
        tally[b+'/'+m]=dict(offers=sum(len(r['cache']) for n,r in rows),
            hits=sum(sum(bool(v) for v in r['cache']) for n,r in rows),
            prior_orders=sum(sum(r['cache']) for n,r in rows),
            fragments_times_orders=B*sum(sum(n-old for old in r['cache']) for n,r in rows),
            stored_peak=max(r['stored'] for n,r in rows))
    results=dict(sizes=dict(sizes),seal=a.sha(proof),native_calls=native_calls,
                 score_totals={k:sum(q) for k,q in grades.items()},warm=tally,
                 summary_checked=compare_effects(root,all_events,loads),
                 quality_at_least_95=sum(d['q']>=.95 for *_,d in all_events),
                 max_cpu=max(r['bill']['cpu'] for *_,r,d in all_events),
                 max_kib=max(r['bill']['kib'] for *_,r,d in all_events),
                 max_wire=max(r['wire'] for *_,r,d in all_events),timing=group)
    return results,all_events


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('marking'))
    parser.add_argument('--weights',type=Path,default=Path('work/.cache/marking/learn'))
    parser.add_argument('--library',type=Path,default=Path('work/.cache/marking/loss.so'))
    parser.add_argument('--python-only',action='store_true')
    args=parser.parse_args()
    result,_=run(args.base,args.weights,None if args.python_only else native(args.library))
    print(a.raw(result).decode())


if __name__=='__main__':
    main()
