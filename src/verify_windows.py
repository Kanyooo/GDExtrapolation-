import csv, sys, itertools, math, json, statistics as st
from collections import Counter
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from threadpoolctl import threadpool_limits
wd=Path(__file__).resolve().parent
out=wd.parent
base=out
sys.path.insert(0,str(base/'src'))
import convex_tasks as cv
def load(file):
 with file.open() as f: return list(csv.DictReader(f))
key=lambda x:(x['task'],int(x['seed']),x['h'])
pairs={(key(x),int(x['W'])):x for x in load(base/'checks/pairs.csv')}
older={key(x):x for x in json.load((out/'pep/data/launch_tasks.json').open())}
allruns=[]; profile=[]
def path(task,seed):
    w0,grad,_,L,_,_=cv.task(task,seed)
    for h in cv.STEPS:
        ident=(task,seed,h)
        j,c=cv.plan(h)
        a=float(h)/L
        b=float((3*F(h)+2)/4)/L
        methods={'GD':(0,1.),'rule':(j,c),'terminal_pair':(j,c),'immediate':(0,c),'half_prefix':(j//2,c),'one_pair_later':(j+1,c),'half_increment':(j,1+(c-1)/2),'double_increment':(j,1+2*(c-1)),'matched':(j,1.)}
        tracks={}
        for name,(start,coef) in methods.items():
            w=w0.copy(); z=w; vals=[]
            for i in range(j+80+256):
                g=grad(w)
                vals.append(float(np.linalg.norm(g if z is w else grad(z))))
                if i>=j+80 and (name=='GD' or min(vals)<=tracks['GD'][j+80]): break
                eta=b if (name=='matched' and i>=j) else a
                m=w-eta*g
                end=m-eta*grad(m)
                z=end if i<start or coef==1 else w+coef*(end-w)
                w=end if name=='terminal_pair' else z
            tracks[name]=vals
            assert np.isfinite(vals).all() 
        for W in [40,160]:
            t=j+W//2
            ref=tracks['GD'][t]; p=pairs[(ident,W)]
            for method,vals in tracks.items():
                hit=next(i for i,g in enumerate(vals) if g<=ref)
                if method in ('GD','rule','terminal_pair','matched','immediate'):
                    col={'rule':'sharp','terminal_pair':'terminal'}.get(method,method)
                    assert 2*(t-hit)==int(p[col+'_saved'])
                    assert math.isclose(vals[t],float(p[col+'_norm']),rel_tol=5e-10)
                if W==40 and method!='matched':
                    assert 2*hit==older[ident]['arms'][method]['first_hit']
                allruns.append(dict(task=task,seed=seed,h=h,n_h=2*j,W=W,method=method,saved=2*(t-hit),endnorm=vals[t],ref=ref))
        for i in range(1,81):
            t=j+i
            ref=tracks['GD'][t]
            row=dict(task=task,seed=seed,h=h,n_h=2*j,W=2*i)
            for m in ['GD','rule','terminal_pair','matched','immediate']:
                vals=tracks[m]
                hit=next(u for u,g in enumerate(vals) if g<=ref)
                row[m+'_calls']=2*(t-hit)
                row[m+'_same']=100*(1-vals[t]/ref)
                row[m+'_before']=100*(1-vals[t-1]/ref)
            profile.append(row)
with threadpool_limits(limits=1):
 for task in cv.LOADERS:
    for seed in cv.SEEDS: path(task,seed)
    print(task,'verified',flush=True)
assert len(allruns)==2160 and len(profile)==9600
for name,rows in [('all_controls',allruns),('threshold',profile)]:
    with (base/'checks'/(name+'.csv')).open('w') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
for method in dict.fromkeys(v['method'] for v in allruns):
 for W in [40,160]:
    d=[v['saved'] for v in allruns if v['method']==method and v['W']==W]
    print(method,W,sum(x>0 for x in d),d.count(0),sum(x<0 for x in d),st.median(d),min(d),max(d))
for h in cv.STEPS:
    q=[v for v in profile if v['h']==h]
    print(h,'first',Counter(next((x['W'] for x in g if x['rule_calls']>0),None) for _,g in itertools.groupby(q,key)))
print('All checks passed')
