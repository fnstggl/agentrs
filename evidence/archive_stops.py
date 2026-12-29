"""Save the decisions of every frozen policy, separate from its grades."""
import json,sys,time
from teaching_study import arrays,read,freeze,torch

models,norm,records=freeze()
with open('evidence/teaching_lock.json') as f:
    assert records['records']==json.load(f)['records']
print('repeated freeze cpu',records['cpu'],file=sys.stderr)
rows=[r for b in read(*sys.argv[1:]) for r in b['rows']]
x=norm(arrays(rows)[0]).double()
assert len(rows)==48
for (i,name,view,arch),model in models.items():
    w=model.double()
    if arch=='linear':
        logits=x@w[:-1]+w[-1]
    else:
        layer=(x@w[:112].view(14,8)+w[112:120]).tanh()
        logits=layer@w[120:128]+w[128]
    count=[next((j for j,v in enumerate(row) if v<=0),8) for row in logits.tolist()]
    print(json.dumps([i,name,view,arch,''.join(map(str,count))]))
