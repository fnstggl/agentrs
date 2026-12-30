"""Mixture-free export of successive edits from signed public comparisons."""
from time import process_time
import numpy as np
import torch
from lab.graph import check
from work.route import digest,canonical
from . import project,structure,features
from .fit import restore,ARMS,SIZES,tensors
from .adapt import from_rows

POINTS=(0,1,2,4,8,16,32)


def models(history):
    result={}
    notes=[]
    for n in (0,*SIZES):
        states,report=restore(history,n)
        notes.append(report['digests'])
        for key,(model,opt) in zip(ARMS,states):
            if key=='true' or n==SIZES[-1]:
                result[str(n) if key=='true' else key]=model.eval()
    return result,notes


def old(rows):
    if not rows:
        return [],True
    a,b,y=zip(*rows)
    p=(features.predict([[]],list(zip(a,b)))[0]^(1-y[0])).tolist()
    return [[x,z,q] for x,z,q in zip(a,b,p)],p==list(y)


@torch.no_grad()
def forecast(model,rows):
    context=tensors(*from_rows(rows))
    estimates=model(*context)
    heads=[w[0].numpy() for w,noise in estimates]
    check(len(heads)==3 and np.isfinite(heads).all())
    return heads,dict(inputs=[digest(x.numpy().tobytes()) for x in context],
              outputs=[digest(w.tobytes()) for w in heads],
              noise=[float(z[0,0]) for w,z in estimates])


def propose(models,rows,extended=True):
    t=process_time()
    check(not extended or len(rows) in (16,32))
    dummy,keep=old(rows)
    trace=dict(rows=digest(canonical(rows)),keep=keep,steps={},passes=0,proposals=0)
    graphs={}
    def save(name,spec):
        graphs[name]=[] if keep else spec

    def project_path(heads,mode,tag):
        story=structure.path(heads,mode)
        trace['steps'][tag]=story
        trace['proposals']+=sum(a['options'] for a in story)
        return project.quantize(structure.dense(story[-1]))

    for key,name in [('0','initial'),('100','n100'),('1000','n1000'),('10000','rolling'),
                     ('rotate','rotate'),('blind','blind'),('10000','replay')]:
        if not extended and name in ('rotate','blind','replay'):
            continue
        if not rows:
            save(name,[])
            continue
        heads,detail=forecast(models[key],dummy if name=='blind' else rows)
        trace['passes']+=1
        trace[name]=detail
        spec=project_path(heads,'rolling',name)
        save(name,spec)
        if name=='rolling' and extended:
            save('final',project_path(heads,'final','final'))
            save('single',project_path(heads,'single','single'))
            save('first',project.quantize(heads[0]))
            save('dense',project.quantize(heads[-1]))
            save('stop',project.quantize(structure.dense(trace['steps'][name][0])))
            perm=np.random.default_rng(512847).permutation(8)
            random=[0]*len(features.LINKS)
            for (i,j,d),v in zip(features.LINKS,spec['edges']):
                i,j=int(perm[i]),int(perm[j])
                if not d and i>j:
                    i,j=j,i
                random[features.INDEX[i,j,d]]=v
            save('shuffle',dict(spec,edges=random))
            if keep or np.count_nonzero(spec['edges'])<2:
                a=b=c=spec
                trace['edit']=None
            else:
                a,b,c,trace['edit']=structure.intervene(spec)
            save('cut',a)
            save('sham',b)
            save('restore',c)
    if extended:
        check(graphs['rolling']==graphs['replay']==graphs['restore'])
        check(trace['rolling']==trace['replay'])
        check(trace['steps']['rolling']==trace['steps']['replay'])
    trace['cpu']=process_time()-t
    return graphs,trace
