"""Paired full-gradient tests at fixed inner step and evaluation budget.
Run this file with Python; each model is fitted to its training subset.
The final gradient used for scoring never changes any iteration.
"""
from pathlib import Path
import csv, math, time, concurrent.futures
from fractions import Fraction
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits
from convex_tasks import STEPS, SEEDS, LOADERS, task, plan
OUT=Path(__file__).resolve().parents[1]/"checks"
PERIODS=(2,4,8,16,32)
W=160
@lru_cache(None)
def schedule(step):
    j, coeff=plan(step)
    h=Fraction(step)
    n=2*j
    assert abs(1-h)**n*(1+h*n)<=1
    assert n==2 or abs(1-h)**(n-2)*(1+h*(n-2))>1
    return n,coeff,float((2+3*h)/4)
def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
def run(job):
    name,seed=job
    paired,periods,paths=[],[],[]
    with threadpool_limits(limits=1):
        x0, grad, _, L, _, _=task(name,seed)
        def step(x,rate):
            return x-rate*grad(x)
        def score(x):
            norm=float(np.linalg.norm(grad(x)))
            assert math.isfinite(norm) and norm>0
            return norm
        for st in STEPS:
            h=float(st)
            warm,c2,match=schedule(st)
            key=dict(task=name,seed=seed,h=st,n_h=warm)
            rate=h/L
            prefix=x0.copy()
            prefix_scores=[score(prefix)]
            for i in range(warm):
                prefix=step(prefix,rate)
                if i%2: prefix_scores.append(score(prefix))
            x=prefix
            gd0=score(prefix)
            norms={k:[gd0] for k in ('GD','sharp','terminal','matched','immediate')}
            y,z,u=prefix,prefix,x0
            def pair(x,c):
                return x+c*(step(step(x,rate),rate)-x)
            immediate_prefix=[score(u)]
            for _ in range(warm//2):
                u=pair(u,c2)
                immediate_prefix.append(score(u))
            norms["immediate"][0]=score(u)
            for q in range(2,W+1,2):
                end=step(step(x,rate),rate)
                final=x+c2*(end-x)
                x=end
                y=pair(y,c2)
                z=step(step(z,match/L),match/L)
                u=pair(u,c2)
                for label,v in zip(norms,(x,y,final,z,u)):
                    norms[label].append(score(v))
                paths.append(dict(**key,W=q,**{m:v[-1] for m,v in norms.items()}))
            target=norms["GD"][-1]
            # Follow any late matched-step trajectory to its actual first crossing.
            while min(norms['matched']) > target:
                z=step(step(z,match/L),match/L)
                norms['matched'].append(score(z))
                q=2*(len(norms['matched'])-1)
                assert q<8*W
                paths.append(dict(**key,W=q,GD='',sharp='',terminal='',matched=norms['matched'][-1],immediate=''))
            for w in [40,160]:
                target=norms["GD"][w//2]
                assert all(v>target for v in norms["GD"][:w//2])
                assert min(prefix_scores)>target and min(immediate_prefix)>target
                frac_h=Fraction(st)
                C=(2+3*frac_h)/(4*frac_h)
                ref=w-2*math.ceil(Fraction(w,2)/C)
                row=dict(**key,W=w,coefficient=c2,reference=ref)
                for m,v in norms.items():
                    row[m+"_norm"]=v[w//2]
                    hit=next((2*i for i,s in enumerate(v) if s<=target),None)
                    assert hit is not None
                    row[m+"_saved"]=w-hit
                paired.append(row)
            for k in PERIODS:
                assert W%k==0
                for arm,scale in [('period',k),('common',max(PERIODS))]:
                    coeff=1+(2-h)/(5*h*scale**1.5)
                    assert k*(coeff-1) <= (2-h)/(5*h*k**.5)+1e-14
                    x=prefix.copy()
                    for _ in range(W//k):
                        v=x
                        for _ in range(k):
                            v=step(v,rate)
                        x=x+coeff*(v-x)
                    norm=score(x)
                    ratio=norm/norms['GD'][-1]
                    gain=W*(coeff-1)
                    periods.append(dict(**key,W=W,k=k,arm=arm,c=coeff,N=warm+W,gd_norm=norms['GD'][-1],norm=norm,ratio=ratio,reduction_pct=100*(1-ratio),wc_gain=gain,wc_ratio=(1+h*(warm+W))/(1+h*(warm+W+gain))))
                if k==32: assert periods[-2]['norm']==periods[-1]['norm']
    return paired,periods,paths
def main():
    OUT.mkdir(exist_ok=True)
    jobs=[(name,seed) for name in LOADERS for seed in SEEDS]
    results=[[],[],[]]
    t=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        for job,res in zip(jobs,pool.map(run,jobs)):
            print(job, round(time.perf_counter()-t,2),flush=True)
            for r,part in zip(results,res): r.extend(part)
    for name,rows,num in zip(['pairs.csv','periods.csv','trajectories.csv'],results,[240,1200,9600]):
        assert len(rows)>=num if name=='trajectories.csv' else len(rows)==num
        write(name,rows)
if __name__=='__main__': main()
