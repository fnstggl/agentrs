"""Render the paired contrasts directly from the committed stream measurements."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

r = json.loads(Path('calibration_evidence.json').read_text())
plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'a1','font.family':'DejaVu Sans',
                     'font.size':11,'axes.edgecolor':'#b5bec9','text.color':'#162231',
                     'xtick.color':'#4a5768','ytick.color':'#4a5768'})
blue,red,green,grey = '#0a61ac','#bc432b','#057866','#556477'
fig,ax = plt.subplots(2,2,figsize=(11.8,8.7))
fig.subplots_adjust(left=.095,right=.964,bottom=.117,top=.77,hspace=.89,wspace=.25)
def vals(run,f,k):
    return np.asarray([s['errors'][f][k] for s in r[run]['streams']])
def draw(a,data,color,labels):
    m=data.mean(0)
    h=t.ppf(.975,len(data)-1)*data.std(0,ddof=1)/np.sqrt(len(data))
    x=np.arange(len(m)) if len(m)==5 else np.array(labels)
    a.plot(x,m,c=color,marker='o',ms=5,lw=2)
    a.fill_between(x,m-h,m+h,color=color,alpha=.12,linewidth=0)
    a.set_xticks(x,labels)
    a.spines[['right','top','left']].set_visible(False)
    a.grid(axis='y',color='#e1e6eb')
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=6)
def items(colors,labels):
    return [Line2D([0],[0],color=c,lw=2,marker='o',ms=5,label=n) for c,n in zip(colors,labels)]
fig.text(.042,.946,'When does previous experience help?',size=21,weight='bold')
fig.text(.042,.902,'A.  Prediction error after 32 observations on each new problem. Lower is better.',size=13,weight='bold')
fig.legend(handles=items([red,blue,grey],['Original practice laws','Deliberately related laws','Fixed evidence model']),
           loc='upper left',bbox_to_anchor=(.033,.895),ncol=3,frameon=False)
fig.text(.042,.445,'B.  Error saved by letting the mixer read past example eight. Higher is better.',size=13,weight='bold')
fig.legend(handles=items([green,grey],['8,192 prior investigations','32 prior investigations']),
           loc='upper left',bbox_to_anchor=(.033,.435),ncol=2,frameon=False)
for i,f in enumerate(['switch','wave']):
    a,b=ax[:,i]
    a.set_title(['Switching','Wave'][i],weight='bold',loc='left',pad=9)
    for arm,c in [('original',red),('related',blue),('ensemble',grey)]:
        arr=np.stack([vals('repeat',f,arm+str(n)+'_direct' if arm!='ensemble' else arm)[:,2] for n in r['repeat']['counts']],axis=1)
        draw(a,arr,c,[f'{i:,}' for i in r['repeat']['counts']])
    a.lines[-1].set_linestyle('--')
    a.set_xlabel('Prior investigations',labelpad=7)
    b.axhline(0,color='#aab5bf',lw=1)
    for n,c in [('32',grey),('8192',green)]:
        diff=vals('gate',f,'early'+n)-vals('gate',f,'full'+n)
        draw(b,diff,c,r['gate']['budgets'])
    b.set_xlabel('Observations on the new problem',labelpad=6)
    b.set_ylim(-.023,.077)
    b.text(0,1.04,['Switching','Wave'][i],transform=b.transAxes,weight='bold')
ax[0,0].set_ylabel('Mean squared error')
ax[1,0].set_ylabel('Reduction in error')
fig.text(.042,.029,'Bands show pointwise 95% t intervals over 16 streams. Panels use separate draws. B uses related practice laws only.',size=10,color=grey)
fig.savefig('learning.svg',metadata={'Date':None})
if __name__=='__main__' and '--png' in sys.argv:
    fig.savefig('learning.png',dpi=90)
