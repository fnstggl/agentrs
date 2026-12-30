"""Check relational calibration on the isolated reversal fixture, both possible continuations."""
from .threshold import draw,support,TABLES,DECODER
from .obscured import step
from lab.graph import Program,check
from lab.polarity import compile_relation,head_from_zero,read
from work.route import canonical,digest


def compare(raw,head,t,b):
    vm=Program.load(raw)
    todo=[(vm.initial,0,())]
    seen={(vm.initial,0)}
    for s,d,u in todo:
        for x in range(3):
            v,tag=vm.step(s,x)
            j=t[3*d+x]
            if b[j]!=read(tag,head):
                return list(u+(x,))
            if (v,j) not in seen:
                seen.add((v,j))
                todo.append((v,j,u+(x,)))
    return None


def procedure(early):
    tables,labels=support(early)
    possible=[(TABLES[j].tolist(),DECODER[k].tolist())
              for j,k in zip(tables,labels,strict=True)]
    full,usage=compile_relation(3,possible)
    unsigned,base=compile_relation(3,possible,signed=False)
    same,_=compile_relation(3,list(reversed(possible))+possible*24)
    check(same.dump()==full.dump())
    _,visits=head_from_zero(full.dump(),full.slots,early)
    check(visits.count(0)==1)
    unknown=visits.index(0)
    cut=full.change(unknown,'erase')
    sham=full.change(unknown,'invert')
    restored=sham.change(unknown,'invert')
    check(restored.dump()==full.dump())
    # Keep an independent original for restoration after erasing orientations.
    return possible,{'signed':full,'unsigned':unsigned,'erase':cut,'flip':sham,
                     'reload':same},[usage,base]


def run():
    _,data,goals=draw('test-pair','iid3',12)
    early=data[:16]
    possible,methods,usage=procedure(early)
    result={}
    for name,p in methods.items():
        raw=p.dump()
        head,seen=head_from_zero(raw,p.slots,early)
        vm=Program.load(raw)
        reply=[read(vm.run(w)[-1],head) for w in goals]
        check(all(read(vm.run(w)[-1],head)==y for w,y in early))
        result[name]=dict(raw=raw,sha=digest(raw.encode()),early_counts=seen,
                         early_prediction=digest(canonical(reply)),branches={})
    for table,decoder in possible:
        def actual(w):
            return decoder[step(table,w)]
        rows=early+[(w,actual(w)) for w,_ in data[16:]]
        key=''.join(str(y) for w,y in rows[16:])
        for name,p in methods.items():
            record=result[name]
            raw=record['raw']
            head,covered=head_from_zero(raw,p.slots,rows)
            vm=Program.load(raw)
            pred=[read(vm.run(w)[-1],head) for w in goals]
            mismatch=compare(raw,head,table,decoder)
            branch=dict(count=covered,head=head,first_difference=mismatch,
                        hits=sum(y==actual(w) for w,y in zip(goals,pred,strict=True)),
                        predictions=''.join(map(str,pred)))
            check(record['branches'].setdefault(key,branch)==branch)
            if name in ('signed','flip','reload'):
                check(mismatch is None and branch['hits']==64)
            if name=='erase':
                check(mismatch is not None)
    check(len(result['signed']['branches'])==2 and result['signed']==result['reload'])
    check(result['flip']['early_prediction']!=result['signed']['early_prediction'])
    return dict(usage=usage,records=result)


if __name__=='__main__':
    print(canonical(run()).decode())
