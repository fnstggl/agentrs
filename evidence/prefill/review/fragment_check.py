"""Independent field-role reconstruction, byte transport and source selection."""
from random import Random
import struct
import torch
from prefill.review import fields as f, sparse_model_check as model


def ast_payload(raw):
    """Decode the donor payload directly from compiled field updates."""
    code,_ = f.program(raw)
    ops = code['nodes']
    if len(code['initial'])==1:
        return bytes(14)
    f.check(len(code['initial'])==22,'reader cells')
    stores = {node[1]:node[2] for node in ops if node[0]=='write'}
    payload = bytearray()
    for reader in range(7):
        cell = 1+reader
        update = ops[stores[cell]]
        tag = 0
        if update[0]=='select':
            _,test,changed,ignored = update
            f.check(ops[ignored]==['read',cell], 'unselected state')
            eq,ref,one = ops[test]
            f.check(eq=='compare' and ops[one]==['constant',1],'routing predicate')
            lookup,t,allowed = ops[ref]
            f.check(lookup=='gather' and ops[t]==['input'] and len(allowed)==175 and
                    set(allowed)<={0,1} and not any(allowed[:7]+allowed[154:]),'mask')
            for i in range(14):
                bits = set(allowed[7+7*i:14+7*i])
                f.check(len(bits)==1,'amount-dependent membership')
                tag |= min(bits)<<i
            value = ops[changed]
            f.check(value[0]=='gather','update value')
            if value[2]==[min(i,6) for i in range(13)]:
                add,a,b = ops[value[1]]
                f.check(add=='combine' and ops[a]==['read',cell],'capped store')
                value = ops[b]
                if tag:
                    tag |= 1<<14
            f.check(value==['gather',t,[v%7 for v in range(154)]+[0]*21],'literal value')
        else:
            f.check(update==['read',cell],'held field')
        payload.extend(tag.to_bytes(2,'little'))
    return bytes(payload)


def rotate(payload,amount):
    """Relabel the fourteen writer bits independently in each record."""
    out = []
    for value in struct.unpack('<7H',payload):
        f.check(value<2**15 and value!=2**14,'reserved bit or empty Total')
        role = value & (1<<14)
        for i in range(14):
            role |= (value>>i & 1) << ((i+amount)%14)
        out.append(role)
    return struct.pack('<7H',*out)


def interface(g):
    r = Random(17396350+g)
    return r.sample(range(21),21),r.sample(range(21),21)


def inputs(g):
    r = Random(17696350+g)
    words = f.START.copy()
    for j in r.sample(range(21),6):
        writers = r.sample(range(21),3)
        vals = (2,4,6) if j%7==5 else (1,2,4)
        words.append([0]+[7*(u+1)+v for u,v in zip(writers,vals)]+[f.diagnostic(j),154+j])
    return words


def fresh(g,related):
    r = Random((17796350 if related else 17896350)+g)
    out = []
    for n in (5,7,9,10):
        for _ in range(32):
            word = [r.randrange(7)]
            for _ in range(n):
                word.append((1+r.randrange(21))*7+r.randrange(7))
            j = r.randrange(21)
            out.append(word+[f.diagnostic(j),154+j])
    return out


def snapshot(path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params = torch.load(path/'select-live/500.pt',weights_only=True,map_location='cpu')
    f.check(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in params.values()),
            'checkpoint tensors')
    return params,f.sha(b''.join(t.numpy().astype('<f4').tobytes() for t in params.values()))


def local(x,y,params):
    target = [6-z if y[0]==5 else z for z in y]
    shift = [f.arithmetic(k,1,5) for k in range(7)].index(target[1])
    flat = [shift,[0]*21,[0]*21]
    if f.final(model.responses(flat,x))==target:
        return flat,dict(direct=True)
    f.check(shift==0,'nonempty shift')
    e,t = model.replay('live',params,model.cc.features(x,y))
    return model.classify(e,t),dict(logits=[f.sha(v.astype('<f4').tobytes()) for v in (e,t)])


def import_rows(payload,wmap,rmap):
    f.check(len(wmap)==14 and len(rmap)==7 and len(set(wmap))==14 and len(set(rmap))==7
            and all(type(j) is int and 0<=j<21 for j in wmap+rmap),
            'interface')
    f.check(len(payload)==14,'wire length')
    rows = []
    for j,v in zip(rmap,struct.unpack('<7H',payload)):
        f.check(v<2**15 and v!=2**14,'invalid fragment')
        mask = sum(1<<u for i,u in enumerate(wmap) if (v>>i)&1)
        rows.append((j,mask,v>>14))
    return rows


def recipient(g,k,shared):
    donor,flag = f.source(g)[k]
    if donor[0]=='flat':
        return ['flat',1+donor[1]%6 if donor[1] else 0,[],[]],not flag
    rng = Random((17496350 if shared else 17596350)+g)
    fixed = donor[2][:14] if shared else []
    while True:
        w = fixed+[rng.randrange(7) for _ in range(21-len(fixed))]
        if len(set(w))==7:
            break
    if shared:
        r = donor[3][:7]
        rest = [j for j in range(7) for _ in range(3-r.count(j))]
        rng.shuffle(rest)
        r += rest
    else:
        r = rng.sample([i%7 for i in range(21)],21)
    wm,rm = interface(g)
    result = [k,0,[w[wm.index(i)] for i in range(21)],[r[rm.index(i)] for i in range(21)]]
    f.layout(result)
    return result,not flag


def bind(base,direct,payload,roles,x,y):
    """Evaluate candidate and local alternatives on questions of the same reader."""
    mapped = import_rows(payload if payload is not None else bytes(14),*roles)
    shift,laws,masks = base
    out = [shift,laws[:],masks[:]]
    checks,actions = [],[]
    for j,mask,rule in mapped:
        new_mask = masks[j]|mask
        rule = rule if mask else laws[j]
        rows = [(q,6-v if y[0]==5 else v) for q,v in zip(x,y) if q[-1]==154+j]
        def error(chosen,mode):
            selected = {i for i in range(21) if chosen>>i&1}
            return sum(abs(goal-(f.arithmetic((j+shift)%7,q[-2],0) if shift
                                 else model.answer(q,mode,selected))) for q,goal in rows)
        old,new = error(masks[j],laws[j]),error(new_mask,rule)
        yes = not direct and mask!=0 and new<=old
        if yes:
            out[1][j] = rule
            out[2][j] = new_mask
        checks.append([old,new,yes])
        actions.append((j,mask,bool(rows),yes,(out[1][j],out[2][j])!=(laws[j],masks[j])))
    model.relation(out)
    return out,dict(checks=checks,direct=direct),actions
