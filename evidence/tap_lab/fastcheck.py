from core import *
from source import rows
import json
from practice import practice
data=json.load(open('practice.json'))
for i in [0,23,43,89,177,256,301,319]:
    w=rows(i,32)
    check(np.array_equal(table(w),scalar_table(w)))
    x,y,work=practice(i)
    check(y.tolist()==data['per_history'][i]['centered_gain'])
    check(work==data['per_history'][i]['bill'])
print('8 tables and practice outcomes matched')
