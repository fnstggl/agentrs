"""Replay uncertainty-weighted ordinal transfer independently of its runner."""
import argparse
import base64
from collections import Counter
from copy import deepcopy
from itertools import product
import json
import lzma
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import verify_transfer as tr,limit
else:
    import verify_transfer as tr,limit

v,pilot = tr.v,tr.pilot
check,same,sha,raw = v.check,v.same,v.sha,v.raw
TAGS = ('n0','n100','n1000','learned','rotated','magnitude','inclusion',
        'delete','none','wrong','restore','old','compressed')
FITS = ('hard','soft')
LOOKUP = np.full((8,8,2),-1,np.int16)
for k,coord in enumerate(v.LINKS):
    LOOKUP[coord] = k


def read(root,label,h):
    file = root/f'{label}-{h}.xz.b64'
    encoded = file.read_bytes()
    manifest = (root/f'{label}.sha256').read_text().splitlines()
    check(len(manifest)==8 and manifest[h]==f'{sha(encoded)}  matchup/{file.name}','file hash')
    data = lzma.decompress(base64.b64decode(encoded.strip(),validate=True))
    records = list(map(json.loads,data.splitlines()))
    check(data==b''.join(raw(x)+b'\n' for x in records),'canonical archive')
    if label=='uncertain':
        expected = list(product(range(100+4*h,104+4*h),tr.KINDS,tr.SIDES))
        same([(r['group'],r['kind'],r['condition']) for r in records],expected,'coverage')
    if label=='portable':
        same([(t['history'],t['size']) for t in records],[(h,n) for n in (100,1000,10000)],'profiles')
        for k,d in enumerate(records):
            check(len(d['batches'])*20==d['size']-d['previous'],'batches')
            check(d['questions']==120*(d['size']-d['previous']),'practice count')
            if k:
                same(records[k-1]['digests'],d['initial'],'training lineage')
    return records


def reorder(rows):
    # Integer signatures with earlier occurrences in more significant bits.
    signature = [0]*8
    for a,b,_ in rows:
        for mask in a+b:
            signature = [2*x+(mask>>i&1) for i,x in enumerate(signature)]
    perm = sorted(range(8),key=signature.__getitem__)
    table = [sum(((mask>>old)&1)<<j for j,old in enumerate(perm)) for mask in range(256)]
    seq = [[[table[x] for x in a],[table[x] for x in b],s] for a,b,s in rows]
    return seq,perm,[signature[q] for q in perm]


def select(values,perm,identities):
    classes = {}
    for k,(i,j,d) in enumerate(v.LINKS):
        a,b = identities[i],identities[j]
        if not d:
            a,b = sorted((a,b))
        classes.setdefault((a,b,d),[]).append(k)
    occupied,chosen = set(),[]
    for group in sorted(classes.values(),key=lambda ids:-float(np.mean(values[ids]))):
        pairs = [tuple(sorted(v.LINKS[k][:2])) for k in group]
        if len(pairs)!=len(set(pairs)) or occupied.intersection(pairs) or len(chosen)+len(group)>6:
            continue
        occupied.update(pairs)
        for k in group:
            i,j,d = v.LINKS[k]
            a,b = perm[i],perm[j]
            if not d:
                a,b = sorted((a,b))
            chosen.append([a,b,d])
    return sorted(chosen)


def weights(cache,h,training,portable):
    import torch
    from torch import nn
    revision = v.load(cache,h,training)['rolling']
    torch.manual_seed(873122+h)
    init = nn.ModuleDict(dict(
        encode=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU()),
        evaluate=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))))
    init.register_parameter('scale',nn.Parameter(torch.zeros(())))
    init.eval()
    check(v.weights_digest(init.state_dict())==portable[0]['initial'][0],'portable start')
    versions = {'n0':init}
    for rec,tag in zip(portable,('n100','n1000','learned'),strict=True):
        file = cache/f"portable-{h}-{rec['size']}.pt"
        check(sha(file.read_bytes())==rec['checkpoint'],'checkpoint file')
        params = torch.load(file,map_location='cpu',weights_only=True)
        for j,(w,_) in enumerate(params):
            check(v.weights_digest(w)==rec['digests'][j],'checkpoint tensors')
            if j==0 or tag=='learned':
                m = deepcopy(init)
                m.load_state_dict(w)
                versions[tag if j==0 else 'rotated'] = m
    return revision,versions


def inferred(seq,model,meta):
    import torch
    rev,networks = model
    inputs = v.model_inputs(seq)
    heads,_ = v.forward(rev,inputs)
    with torch.inference_mode():
        a,b,c = [torch.from_numpy(x[None]) for x in heads]
        initial,delta,descriptor = [torch.from_numpy(x) for x in inputs]
        normalized = delta/(1+delta.square().mean(-1,keepdims=True).sqrt())
        def residual(margin):
            return (normalized*torch.sigmoid(-margin[:,:,None]/2)).sum(1)/len(seq)**.5
        r = residual(initial)
        s = residual(initial+(delta@c.unsqueeze(-1)).squeeze(-1))
        cols = [abs(a),abs(b),abs(c),abs(a-c),abs(b-c),abs(r),abs(s),r*c,s*c,
                normalized.square().mean(1),normalized.abs().amax(1)]
        data = torch.cat((torch.stack(cols,-1),descriptor),dim=2)
        check(sha(data.numpy().tobytes())==meta['forecast'],'unsigned features')
        ratings = dict(magnitude=abs(heads[-1]))
        for name,m in networks.items():
            z = m['encode'](data)
            context = torch.cat([z,z.mean(1,keepdim=True).expand_as(z)],dim=2)
            value = torch.nn.functional.softplus(m['evaluate'](context).squeeze(-1)-2.)+.0001
            ratings[name] = value[0].numpy()
    return ratings


def orient(rows):
    a,b,y = rows[0]
    check(a==b and y in (0,1),'orientation question')
    orientation = 1-y
    normalized = [[u,v,z^orientation] for u,v,z in rows]
    return normalized,orientation


def sample(rows,draw,seed,expected):
    seq,flip = orient(rows)
    check(flip==int(len(rows)==8),'orientation polarity')
    bank,log = draw(seq,size=8192,seed=seed,shortcut=False)
    same(dict(log,orientation=flip),expected,'draw replay')
    check(len(bank)==8192 and log['flip']==0,'changed hypotheses')
    g = np.asarray(bank,dtype=np.int16)
    i,j,d,sign = g.transpose(2,0,1)
    idx = LOOKUP[i,j,d]
    check(idx.shape==(8192,6) and idx.min()>=0 and (abs(sign)==1).all(),'draw syntax')
    check(np.all(np.diff(np.sort(v.SITES[idx],axis=1),axis=1)>0),'uniqueness')
    check(np.isin(d.sum(1),[0,3]).all(),'delay counts')
    w = np.zeros((8192,84),np.int8)
    w[np.arange(8192)[:,None],idx] = sign
    margin,design = pilot.features([x[:2] for x in rows])
    raw_bits = margin+w@design.T>=0
    check(np.all((raw_bits^flip)==[p[2] for p in rows]),'draw violates paid response')
    return w


def provenance(source,old,donor,model,draw,keys):
    payload,meta = donor['payload'],donor['meta']
    check(set(payload)==set(TAGS),'sender arms')
    check(meta['rows']==sha(source['paid'][:16]),'donor prefix')
    same(meta['networks'],keys,'models')
    check(set(meta['ratings'])==set(TAGS[:7]),'rating coverage')
    seq,perm,ties = reorder(source['paid'][:16])
    w = sample(seq,draw,519303,meta['draw'])
    scores = inferred(seq,model,meta) if model else {}
    scores['inclusion'] = np.count_nonzero(w,axis=0)/8192
    for tag,values in scores.items():
        check(sha(values.tobytes())==meta['ratings'][tag],('scores',tag))
        same(select(values,perm,ties),payload[tag],('selection',tag))
    for tag in payload:
        tr.bind(payload[tag],list(range(8)))
    same(payload['old'],old['wire'],'old recipient support')
    same(payload['compressed'],old['alternative'],'compressed support')
    check(not payload['delete'] and not payload['none'],'no transfer')
    check(payload['learned']==payload['wrong']==payload['restore'],'same sender')
    return len(set(ties))


def reweighted(w,ids):
    # Independently sum by overlap class. This preserves duplicate draws.
    overlap = np.abs(w[:,ids]).sum(axis=1,dtype=np.int32)
    histogram = np.bincount(overlap,minlength=7)
    masses = np.left_shift(1,np.arange(7))
    denominator = int(histogram@masses)
    total = np.zeros(84,np.int64)
    for h in np.flatnonzero(histogram):
        total += int(masses[h])*w[overlap==h].sum(0,dtype=np.int64)
    check(denominator>=len(w) and denominator<=64*len(w),'mass')
    return v.integer(total/denominator),dict(denominator=denominator,frequency=histogram.tolist())


def policies(rows,names,payload,detail,draw):
    w = sample(rows,draw,519304,detail['recipient'])
    paid = tr.design(rows)
    old = bool(np.all(paid[-1]))
    check(old==detail['keep']==bool(detail['recipient']['old']),'stop condition')
    default = detail['fit']['none']['hard']['default']
    full,it = tr.fit(paid,list(range(84)))
    tr.verify_fallback(full,default)
    check(set(detail['fit'])==set(TAGS),'fit coverage')
    graphs = {}
    for tag in TAGS:
        order = names[1:]+names[:1] if tag=='wrong' else names
        ids = tr.bind(payload[tag],order)
        soft,evidence = reweighted(w,ids)
        use = ids or default
        z,n = tr.fit(paid,use)
        wire = raw(payload[tag])
        log = dict(global_steps=it,keep=old,supplied=ids,used=use,default=default,
                   local_steps=n,payload_bytes=len(wire))
        expected = dict(evidence,payload=sha(wire),hard=log)
        same({k:x for k,x in detail['fit'][tag].items() if k!='cpu'},expected,('posterior update',tag))
        graphs['soft_'+tag] = [] if old else soft
        graphs['hard_'+tag] = [] if old else v.integer(z)
    return graphs


def judge(graphs,info,questions,truth,head,interpreter):
    labels = np.asarray([pilot.answer(truth,head,a,b) for a,b in questions.pairs],np.uint8)
    check(sha(graphs)==info['lock'],'graph lock')
    same(graphs,info['graphs'],'received graphs')
    by_graph = {}
    scores = {}
    for key,spec in graphs.items():
        identity = raw(spec)
        if identity not in by_graph:
            code = v.program(spec)
            syntax = json.loads(code)
            expected = v.arithmetic(spec,questions.design)
            if interpreter:
                check(np.array_equal(expected,pilot.run(code,questions.words)),'D01 execution')
            outcomes = (expected^head).astype(np.uint8)
            hits = outcomes==labels
            by_graph[identity] = dict(hash=sha(code),head=head,bytes=len(code),
                 nodes=len(syntax['nodes']),cells=len(syntax['initial']),
                 iid=int(hits[:512].sum()),equal=int(hits[512:].sum()),pred=sha(outcomes.tobytes()))
        scores[key] = by_graph[identity]
    same(scores,info['score'],'terminal outcomes')
    same({k:t['hash'] for k,t in scores.items()},info['exports'],'export bytes')
    for mode in FITS:
        check(scores[mode+'_learned']==scores[mode+'_restore'],'restoration')
        check(scores[mode+'_delete']==scores[mode+'_none'],'deletion')
    unique = len({x['hash'] for x in scores.values()})
    receipt = info['judge']
    check((receipt['frames'],receipt['fits'],receipt['programs'])==(22528*unique,26,unique),
          'execution charge')
    return len(by_graph) if interpreter else 0


def check_recipient(old,row,draw,execute):
    ids = ('group','kind','condition')
    keys = [old[k] for k in ids]
    same(keys,[row[k] for k in ids],'recipient identity')
    check(row['target']==sha(old),'original case commitment')
    alias,names,_,truth,paid = tr.recipient(*keys)
    same([names,truth,paid],[old['names'],old['truth'],old['input']],'fresh law')
    head = 1-paid[0][2]
    check(head==1,'inversion')
    graphs = policies(paid,names,row['sender']['payload'],row['detail'],draw)
    questions = tr.Questions(alias)
    check(sha([[word,pilot.answer(truth,head,a,b)] for word,(a,b) in
               zip(questions.words,questions.pairs)])==old['test'],'same endpoints')
    replayed = judge(graphs,row,questions,truth,head,execute)
    for current,prior in [('old','transfer'),('compressed','posterior'),('delete','delete')]:
        same(row['score']['hard_'+current],old['score'][prior],'matched hard fit')
    return replayed


def version_keys(portable):
    return dict(n0=portable[0]['initial'][0],n100=portable[0]['digests'][0],
                n1000=portable[1]['digests'][0],learned=portable[2]['digests'][0],
                rotated=portable[2]['digests'][1])


def replay(root,cache):
    experiments,profiles = [],[]
    executed = tied = 0
    with limit.posterior(root) as draw:
        for h in range(8):
            training = v.read(root,'training',h)
            rivals = {(z['group'],z['kind']):z for z in v.read(root,'rivals',h)}
            held = {(z['group'],z['kind']):z for z in v.read(root,'held',h)}
            previous = tr.read(root,h)
            portable = read(root,'portable',h)
            cases = read(root,'uncertain',h)
            identity = training[-1]['digests'][0]
            check(all(f['source']==identity for f in portable),'source checkpoint')
            models = weights(cache,h,training,portable) if cache else None
            history = {}
            for i,(old,r) in enumerate(zip(previous,cases,strict=True)):
                key = r['group'],r['kind']
                try:
                    original = held[key]['data']['16']
                    check(sha(original)==old['source']==held[key]['lock'],'previous rolling donor')
                    check(sha(rivals[key])==held[key]['rivals'],'previous conventional donor')
                    same(old['wire'],tr.slots_of(original['graphs']['rolling']),'rolling roles')
                    compressed = rivals[key]['cap']['16']['graphs']['compressed']
                    same(old['alternative'],tr.slots_of(compressed),'compressed roles')
                    sender = r['sender']
                    check(sender['meta']['revision']==identity,'revision id')
                    if key in history:
                        same(history[key],sender,'same sender across conditions')
                    else:
                        unique = provenance(rivals[key],old,sender,models,draw,version_keys(portable))
                        tied += int(unique<8)
                        history[key] = sender
                    executed += check_recipient(old,r,draw,i==0)
                except Exception as e:
                    raise ValueError((h,key,r['condition'],str(e))) from e
            check(len(history)==8,'unique donor count')
            print('Replayed history',h,file=sys.stderr)
            profiles.extend(portable)
            experiments.extend(cases)
    return experiments,profiles,dict(vm_programs=executed,tied_signatures=tied)


def accounting(rows,train):
    cost,peak = Counter(),Counter()
    for t in train:
        cost.update(training_cpu=t['cpu'],training_wall=t['wall'],practice=t['questions'],
                    intact=t['fitting'][0],rotated=t['fitting'][1],batches=len(t['batches']))
        peak |= Counter(train=t['peak'],parameters=t['parameters'],checkpoint=t['bytes'])
    for r in rows:
        if r['condition']=='aligned':
            z = r['sender']['meta']
            cost.update(sender_cpu=z['cpu'],sender_samples=z['draw']['size'],
                        network=z['network_cpu'],source_choices=16)
        detail,bill = r['detail'],r['judge']
        cost.update(receiver_cpu=r['cpu'],draw_cpu=detail['draw_cpu'],grade_cpu=bill['all_cpu'],
                    recipient_samples=detail['recipient']['size'],recipient_choices=8,frames=bill['frames'],
                    fits=bill['fits'],wire_bytes=len(raw(r['sender']['payload']['learned'])))
        peak |= Counter(held=r['peak'])
    return dict(cost),dict(peak)


def summarize(rows,train,diagnostic,report):
    cost,peak = accounting(rows,train)
    same(cost,report['cost'],'work totals')
    same(peak,report['peak'],'resource peaks')
    panels,contrasts,brief = {},{},{}
    def value(r,name):
        return r['score'][name]['iid']
    for kind,side in product(tr.KINDS,tr.SIDES):
        key = kind+'/'+side
        units = [r for r in rows if (r['kind'],r['condition'])==(kind,side)]
        check(len(units)==32,'stratum')
        panel = dict(protected=sum(r['detail']['keep'] for r in units),arms={},payload={})
        for tag in TAGS:
            packets = [r['sender']['payload'] for r in units]
            panel['payload'][tag] = dict(terms=sum(len(p[tag]) for p in packets),
                       same_as_learned=sum(p[tag]==p['learned'] for p in packets))
            for mode in FITS:
                name = mode+'_'+tag
                hits = [value(r,name) for r in units]
                panel['arms'][name] = dict(iid=sum(hits),equal=sum(r['score'][name]['equal'] for r in units),
                                histories=[sum(hits[j:j+4]) for j in range(0,32,4)])
        def pair(a,b):
            delta = [value(r,a)-value(r,b) for r in units]
            contrasts[f'{key}/{a}-{b}'] = [sum(delta[j:j+4]) for j in range(0,32,4)]
        for mode in FITS:
            for tag in set(TAGS)-{'restore','none','learned'}:
                pair(mode+'_learned',mode+'_'+tag)
            if side=='misleading':
                pair(mode+'_delete',mode+'_learned')
        for tag in ('learned','old','delete','inclusion'):
            pair('soft_'+tag,'hard_'+tag)
        panels[key] = panel
        def total(mode,tag):
            return panel['arms'][mode+'_'+tag]['iid']
        brief[key] = {mode:{tag:total(mode,tag) for tag in
                              ('learned','delete','wrong','rotated','old','compressed','inclusion')}
                      for mode in FITS}
        brief[key].update(keep=panel['protected'],changed_bytes=sum(
            r['exports']['soft_learned']!=r['exports']['soft_delete'] for r in units),
            learned_as_inclusion=panel['payload']['inclusion']['same_as_learned'])
    same(panels,report['table'],'tables')
    paired = {k:v.interval(z,len(contrasts)) for k,z in contrasts.items()}
    same(paired,report['paired'],'clustered contrasts')
    return dict(histories=8,donors=64,recipients=128,orientation_corrected=128,
                posterior_draws=cost['sender_samples']+cost['recipient_samples'],
                comparisons=len(paired),grades=cost['fits'],bill_frames=cost['frames'],
                panels=brief,denominator=16384,summary=sha(report),**diagnostic)


def fixture():
    # Equal plans lose on the inverted channel. A negative co-occurrence
    # also makes A lose to isolated members on the underlying score.
    zero = [0]*5
    first,second = [3,0,0,0,0],[1,0,2,0,0]
    rows = [[zero,zero,0],[first,second,1]]
    normalized,flip = orient(rows)
    check(flip==1 and [x[-1] for x in normalized]==[1,0],'orientation fixture')
    check(pilot.answer([[0,1,0,-1]],flip,first,second)==1,'inverted interaction')
    # Repeated graphs and both signs must retain their own mass.
    w = np.zeros((4,84),np.int8)
    w[0,0] = w[3,0] = w[2,1] = 1
    w[1,0] = -1
    a,stats = reweighted(w,[0])
    same(stats,dict(denominator=7,frequency=[1,3,0,0,0,0,0]),'tilt masses')
    same(a,v.integer(np.r_[2/7,1/7,np.zeros(82)]),'signed tilt')
    same(reweighted(w,[])[0],v.integer(w.mean(0)),'unweighted average')
    # Fully correlated slots shift together, so a factor of two per
    # occurrence can multiply the marginal odds by four.
    w = np.zeros((2,84),np.int8)
    w[1,:2] = 1
    check(reweighted(w,[0,1])[1]['denominator']==5,'coincidence prior')
    # A fully tied history has no legal whole orbit with at most six sites.
    _,perm,cls = reorder([[zero,zero,1]])
    check(select(np.arange(84),perm,cls)==[],'orbit selection')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',nargs='?',type=Path,default=Path('matchup'))
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--test',action='store_true')
    options = parser.parse_args()
    fixture()
    if options.test:
        print('Fixtures passed')
        return
    checkfile = options.root/'uncertainty.json'
    data = replay(options.root,options.cache)
    report = summarize(*data,json.loads(checkfile.read_bytes()))
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
