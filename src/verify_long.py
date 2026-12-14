import csv,sys
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D/'src'))
import convex_tasks as cv
rows=[]
with threadpool_limits(limits=1):
  for task in cv.LOADERS:
    for seed in cv.SEEDS:
        x,grad,_,L,_,_=cv.task(task,seed)
        j,c=cv.plan('1.99'); step=1.99/L
        assert 2*j==724
        y=x.copy()
        base=[];feedback=[]
        def advance(v):
            u=v-step*grad(v)
            return u-step*grad(u)
        for n in range(0,724+1595,2):
            g=float(np.linalg.norm(grad(x))); z=float(np.linalg.norm(grad(y)))
            base.append(g);feedback.append(z)
            if n==724+1594:break
            x=advance(x)
            y=x.copy() if n<2*j else y+c*(advance(y)-y)
        assert np.all(np.diff(base)<0)
        e=[2*(i-next(q for q in range(i+1) if feedback[q]<=t)) for i,t in enumerate(base)]
        first=2*next(i for i,x in enumerate(e) if x>0)-724
        assert first==(1584 if task=='diabetes_ridge' else 1592)
        assert e[-1]==2
        rows.append(dict(task=task,seed=seed,W_first=first,W1594_saved=e[-1]))
print('verified',len(rows))
with (D/'checks/first_199.csv').open('w') as f:
    w=csv.DictWriter(f,list(rows[0])); w.writeheader();w.writerows(rows)
