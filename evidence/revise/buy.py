from revise.experiment import *
from revise.lookahead import *
from revise.discovery import pick
def execute(base):
    models,receipt=fit_models()
    t=time.process_time()
    buyer,credit,r=fit_buyer(models[0])
    receipt.update(policy=r,policy_cpu=time.process_time()-t)
    def selector(M):
        return lambda s,res,ids,y:pick(s,candidate(s,ids,y,M),ids,True,legacy=True)
    for pol,fn in [('learned',buyer),('credit',credit),('planning',Buyer()),('fixed',selector(None)),('shuffled',selector(models[1]))]:
        run(str(Path(base)/pol),models,list(rows([pol],range(200,216),False)),fn,receipt)
        print(pol,flush=True)
if __name__=='__main__':
    import sys
    execute(sys.argv[1])
