import numpy as np
import csv
from fractions import Fraction
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from threadpoolctl import threadpool_limits
X0,y0=load_diabetes(return_X_y=True)
steps=('0.5','1','1.221','1.5','1.6','1.75','1.9','1.99')
base=Path(__file__).resolve().parents[1]/'checks'
with (base/'periods.csv').open() as f:
    tab={(int(x['seed']),x['h'],int(x['k']),x['arm']):x for x in csv.DictReader(f) if x['task']=='diabetes_ridge'}
errors=[]
W=160
rows=[]
with threadpool_limits(limits=1):
    for seed in range(5):
        idx,_=train_test_split(np.arange(len(y0)),train_size=0.8,random_state=seed)
        X=np.ascontiguousarray(StandardScaler().fit_transform(X0[idx]))
        y=y0[idx]
        y=(y-y.mean())/y.std()
        n,d=X.shape
        Gram=X.T@X/n
        maxeig=np.linalg.eigvalsh(Gram)[-1]
        penalty=maxeig/1000
        L=maxeig+penalty
        # Obtain curvature and initial gradient in the orthonormal basis of the right singular vectors.
        U,s,Vh=np.linalg.svd(X,full_matrices=False)
        eig=s**2/n+penalty
        g0=-(s/n)*(U.T@y)
        for st in steps:
            h=Fraction(st)
            nh=2
            while abs(1-h)**nh*(1+h*nh)>1: nh+=2
            h=float(h)
            p=1-h*eig/L
            gw=g0*p**nh
            gd=np.linalg.norm(gw*p**W)
            rawgd=float(tab[seed,st,2,'period']['gd_norm'])
            for k in (2,4,8,16,32):
                def coef(j):
                    return 1+(2-h)/(5*h*j**1.5)
                def gn(c):
                    return np.linalg.norm(gw*(1+c*(p**k-1))**(W//k))
                rule=gn(coef(k));common=gn(coef(32))
                for arm,z in [('period',rule),('common',common)]:
                    errors.append(abs(z/gd/float(tab[seed,st,k,arm]['ratio'])-1))
                rows.append(dict(seed=seed,h=st,k=k,n_h=nh,W=W,GD_norm=gd,rule_norm=rule,common_norm=common,rule_over_gd=rule/gd,common_over_gd=common/gd,GD_relative_error=abs(gd/rawgd-1)))
out=base/'ridge_spectral.csv'
with out.open('w') as f:
    c=csv.DictWriter(f,rows[0].keys())
    c.writeheader()
    c.writerows(rows)
assert len(errors)==400 and max(errors)<1e-9
print('Max relative error of 400 endpoint ratios vs SVD',max(errors))
