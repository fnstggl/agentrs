"""Audit all four-valued action comparisons using frozen recurrent parameters."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

if __package__:
    from . import check_buyers as b
else:
    import check_buyers as b

check,c=b.check,b.c


def state_input(y,mask,ends):
    # Public design has 8 solos and 22 distinct ordered joint lines.
    z=y[:,2:10]
    s=1.-2*(z.sum(dim=1)<0).float()
    gain=((z*s[:,None]).sort(1,descending=True).values[:,:4].mean(1)/39).clamp(.85,1.15)*s
    src=(z/gain[:,None]).unsqueeze(-1).expand(-1,8,8)
    a,d=ends.T
    n=torch.zeros((len(z),8,8))
    joint=torch.zeros_like(n)
    n[:,a,d]=mask[:,10:].float()
    joint[:,a,d]=y[:,10:].masked_fill(~mask[:,10:],0.)
    joint/=gain[:,None,None]
    diff=((joint-src-src.transpose(1,2))+46)/5*n
    pair=(joint-27)*n/8
    matrix=torch.stack([(src-35)/6,(src.transpose(1,2)-35)/6,(src-src.transpose(1,2))/10,
                        (gain.abs()-1)[:,None,None].expand_as(n),torch.eye(8).expand_as(n),n,
                        n.transpose(1,2),pair,pair.transpose(1,2),diff,diff.transpose(1,2)],dim=-1)
    return matrix,gain


def forward(params,y,mask,ends,tables):
    # Batched version of the independent writer_infer arithmetic.
    def linear(key,x):
        return F.linear(x,params[key+'.weight'],params[key+'.bias'])
    def normal(x):
        return F.layer_norm(x,(48,),params['norm.weight'],params['norm.bias'])
    features,g=state_input(y,mask,ends)
    h=linear('start.2',F.silu(linear('start.0',features)))
    cell=[params['cell.'+k] for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    for _ in range(2):
        v=normal(h)
        blocks=[v,v.transpose(1,2)]
        for aggregate in (v.mean(2),v.amax(2)):
            blocks.extend([aggregate.unsqueeze(2).expand_as(v),aggregate.unsqueeze(1).expand_as(v)])
        msg=torch.cat(blocks,-1).reshape(-1,288)
        h=torch.gru_cell(msg,h.reshape(-1,48),*cell).view_as(h)
    h=normal(h)
    lag,adjust=linear('context',h.mean((1,2))).T
    scale=(g.abs()+.095*adjust.tanh()).clamp(.85,1.15)*g.sign()
    raw=linear('bind',h).squeeze(-1)
    diag=torch.eye(8,dtype=torch.bool)
    z=raw.clamp(-12,12)
    z=torch.where(diag,z,torch.logaddexp(z,z.mT))
    for _ in range(12):
        unit=torch.logsumexp(z,2)/2
        z=z-unit.unsqueeze(2)-unit.unsqueeze(1)
    route=z+F.logsigmoid(raw-raw.mT).masked_fill(diag,0)
    storage=linear('storage',h).reshape(-1,8,8,2,25)
    free=linear('single',h.diagonal(dim1=1,dim2=2).transpose(1,2))
    mass=route.exp()
    singles=mass.diagonal(dim1=1,dim2=2).unsqueeze(-1)*free.softmax(-1)
    time=torch.stack([-.5*lag,.5*lag],1).softmax(1)
    links=storage.softmax(-1)*time[:,None,None,:,None]*mass.masked_fill(diag,0)[...,None,None]
    mix=torch.cat([links.permute(0,3,1,2,4).flatten(1),singles.flatten(1)],1)
    pred=(mix@tables)*scale[:,None]
    return (route,storage,free,lag,scale),pred


def mask_plan(part):
    gen=torch.Generator().manual_seed(392005+part)
    permutation=torch.argsort(torch.rand(100,22,generator=gen),dim=1)+10
    length=torch.randint(0,6,(100,1),generator=gen)
    validate=permutation[:,:6]
    common=permutation[:,6:11]
    choices=permutation[:,11:15]
    mask=torch.zeros(9,100,32,dtype=torch.bool)
    mask[:,:,:10]=True
    for j,amount in enumerate(length.flatten().tolist()):
        mask[:5,j,common[j,:amount]]=True
        mask[5:,j,common[j]]=True
        for k,index in enumerate(choices[j]):
            mask[1+k,j,index]=True
            mask[5+k,j,index]=True
        check(not mask[:,j,validate[j]].any(),'scoring leakage')
        check(mask[:,j].sum(1).tolist()==[10+amount]+[11+amount]*4+[16]*4,'branch cost')
    return mask,validate,common,choices,length


def value(pred,target):
    error=(pred-target).abs()
    accepted=(error<=2).float()
    soft=1-torch.minimum((error/6)**2,torch.ones_like(error))
    return ((3*accepted+soft)/4).mean(dim=1)


def replay(part,y,net,ends,tables):
    mask,val,common,choices,n=mask_plan(part)
    i=torch.arange(100)[:,None]
    targets=y[i,val]
    utilities=[]
    for j,shown in enumerate(mask):
        # Populate only the purchased slots for this simulated branch.
        visible=y.masked_fill(~shown,0.)
        state,pred=forward(net,visible,shown,ends,tables)
        if not j:
            features=b.features(state,ends,visible[:,2:10],shown[:,10:],pred)
            selected=features[i,choices-10]
        utilities.append(value(pred[i,val],targets))
    start=utilities[0]
    immediate=torch.stack(utilities[1:5],1)-1/128
    delayed=torch.stack(utilities[5:],1)-(6-n)/128
    credit=torch.stack((immediate-start[:,None],delayed-start[:,None]),2)
    return dict(x=selected,y=credit,stop=start,n=n,actions=choices,validation=val,common=common)


def validation(x,y,stop,policies,summary):
    out={}
    for k,params in policies.items():
        reference=summary['arms'][k]['validation']
        input_=x[:,:,:6] if k=='blind' else x
        pred=b.predict(params,input_)
        check(c.sha(pred.numpy().tobytes())==reference['prediction'],'value predictions')
        winners=pred.argmax(1)
        a=torch.arange(len(y))[:,None]
        h=torch.arange(2)[None,:]
        achieved=y[a,winners,h]
        entropy=x[:,:,9].argmax(1)
        entropy_credit=y[torch.arange(len(y)),entropy]
        facts=dict(mse=((y-pred)**2).mean((0,1)).tolist(),expected=pred.amax(1).mean(0).tolist(),
                   achieved=achieved.mean(dim=0).tolist(),average=y.mean((0,1)).tolist(),
                   entropy=entropy_credit.mean(dim=0).tolist(),stop=float(stop.mean()),
                   histogram=[[(v==i).sum().item() for i in range(4)] for v in winners.T])
        check(facts=={key:value for key,value in reference.items() if key!='prediction'},'credit report')
        out[k]=dict(achieved=facts['achieved'],mse=facts['mse'],
                    negatives=(pred.amax(1)<0).sum(0).tolist())
    return out


@torch.no_grad()
def run(root):
    net,policies=b.models(root)
    words,ends,table=b.design()
    public=b.read(b.BASE/'practice.json')['shards']
    summary=b.read(b.BASE/'credit.json')
    check(len(public)==len(summary['blocks'])==100,'blocks')
    reserved=[]
    tags=[]
    histogram=torch.zeros(6,dtype=torch.long)
    for j,meta in enumerate(summary['blocks']):
        archive=torch.load(root/'credit'/f'{j}.pt',map_location='cpu',weights_only=True)
        source=archive.pop('data')
        check(archive['source']==meta['source']==public[j]['reply'],'practice input')
        check(archive['sha']==meta['sha']==b.win.object_sha(source),'credit hash')
        data,_=b.pc.shard(public[j],j)
        expected=replay(j,torch.tensor(data,dtype=torch.float32),net,ends,table)
        check(set(source)==set(expected),'fields')
        for k in source:
            check(torch.equal(source[k],expected[k]),'branch '+k)
        tags.append(archive['sha'])
        histogram+=torch.bincount(expected['n'].flatten(),minlength=6)
        if j>=90:
            reserved.append(source)
    arrays=[torch.cat([v[k] for v in reserved]) for k in ('x','y','stop')]
    result=validation(*arrays,policies,summary)
    rotation=torch.randint(1,4,(9000,1),generator=torch.Generator().manual_seed(18355))
    check((rotation%4!=0).all(),'scrambled label identity')
    return dict(blocks=c.sha(tags),cases=10000,values=80000,forecasts=90000,assessment_targets=60000,
                prefix_sizes=histogram.tolist(),validation=result,
                specified_rotations=torch.bincount(rotation.flatten()).tolist()[1:])


if __name__=='__main__':
    print(c.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/.cache/runoff'))).decode())
