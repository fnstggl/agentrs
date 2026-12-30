import numpy as np
from grow import Bank,compile_dag,operands
from grammar import words
from lab.graph import Program
from lab.integer_batch import run
from practice import lesson

def check():
    bank,y,s=lesson(700)
    sample=bank.x[:6]
    for j in range(len(bank.expr)):
        vm=compile_dag(bank.g,bank.expr,j)
        actual=run(Program.load(vm.dump()),words(sample))[:,-1]
        assert np.array_equal(actual,bank.s[j,:6]),j
    ids=np.arange(13)
    f,_,_=bank.data(ids,y[ids])
    assert np.array_equal(f,bank.data(ids,y[ids])[0])
    print('D01',len(bank.expr),'six inputs each. All agree.')
if __name__=='__main__':check()
