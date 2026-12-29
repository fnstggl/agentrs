"""Four contiguous held-out blocks of source histories."""
from value_learn import *
d=get()
blocks=[]
for i in range(4):
    trainset=[r for j,r in enumerate(d) if j//24!=i]
    blocks.append(train(features(trainset))['immediate'])
print(json.dumps(blocks))
