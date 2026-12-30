"""Observe the pruning decision on the measured trace. No changes to the worker."""
import context,json,sys,numpy as np
from photo_check import source
from count import fixed

def spine(g):
    result=[]
    for _ in range(5):
        op,l,r=g
        if type(l)==int:result.append((op,l));g=r
        else:result.append((6 if op==4 else op,r));g=l
    return tuple(result),g

def main():
    model=[np.array(v,'f') for v in json.load(open('binding.json'))['params']]
    for r in map(json.loads,open('photo.jsonl')):
        if r['scores']['live'][0]==256:continue
        path,sibling=spine(source(r['i'],r['side']))
        print('case',r['i'],r['side'],'path',path,'terminal',sibling)
        raw=list(r['first'])
        saved=[]
        for stage,width in zip(r['trace'],[6,8,14]):
            X,Y=map(np.array,zip(*raw))
            bank,saved,stats,cpu=context.solve(X,Y,model,'learn',width,old=saved)
            assert bank[0]==fixed(stage['chosen'])
            print(len(raw),'prefix retained',[path[:j] in saved for j in range(1,6)],
                'true complete',context.fill(path,sibling) in bank,'alternatives',len(bank),'fallback',stats.get('fallback',0))
            if len(raw)<16:raw.extend(zip(stage['offer']['words'],stage['reply']))
        if len(bank)>1:print('competitors',bank[:3])
if __name__=='__main__':main()
