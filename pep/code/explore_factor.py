"""Full-interpolation PEP with a bounded scalar search; numerical evidence only.
The scalar search is not a certificate of the global optimum."""
import sys, json, time, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threshold import critical_alpha
import numpy as np
import cvxpy as cp
from scipy.optimize import minimize_scalar

def run(N):
    d=N+2;e=np.eye(d);zero=np.zeros(d)
    g=list(e[1:])+[zero]
    x=[(N+1)*e[0]-e[1:i+1].sum(axis=0) for i in range(N)]
    x += [(N+1)*e[0]-e[1:N+1].sum(axis=0),zero]
    dx=[zero]*N+[-e[1:N+1].sum(axis=0)/N,zero]
    G=cp.Variable((d,d),symmetric=True);F=cp.Variable(N+1)
    f=list(F)+[0];a=cp.Parameter(nonneg=True)
    cons=[G>>0,G[-1,-1]==1];res=[]
    for i in range(N+2):
        for j in range(N+2):
            if i==j:continue
            v=x[i]-x[j];dv=dx[i]-dx[j];w=g[i]-g[j]
            M=(np.outer(g[j],v)+np.outer(v,g[j])+np.outer(w,w))/2
            Md=(np.outer(g[j],dv)+np.outer(dv,g[j]))/2
            r=f[i]-f[j]-cp.sum(cp.multiply(G,M))-a*cp.sum(cp.multiply(G,Md))
            res.append(r);cons.append(r>=0)
    prob=cp.Problem(cp.Minimize(G[0,0]),cons)
    history=[];start=time.time()
    def evaluate(alpha):
        a.value=alpha
        prob.solve(solver='CLARABEL',tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9,max_iter=250)
        gain=(N+1)*(np.sqrt(prob.value)-1)
        row=dict(alpha=float(alpha),gain=float(gain),status=prob.status,
            residual=min(float(r.value) for r in res),eigmin=float(np.linalg.eigvalsh(G.value)[0]))
        history.append(row)
        return -gain
    crit=float(critical_alpha(N))
    evaluate(crit)
    result=minimize_scalar(evaluate,bounds=(crit,min(.999,N/(N+1+crit))),method='bounded',options={'xatol':3e-5,'maxiter':25})
    best=min(history,key=lambda r:-r['gain'])
    out=dict(N=N,alpha_critical=crit,alpha_opt_numerical=best['alpha'],gain_opt_numerical=best['gain'],
        alpha_ratio=best['alpha']/crit,gain_ratio=best['gain']/crit,elapsed=time.time()-start,history=history)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('N',type=int,nargs='+');args=parser.parse_args()
    (Path(__file__).resolve().parents[1]/'outputs').mkdir(exist_ok=True)
    for N in args.N:
        r=run(N)
        (Path(__file__).resolve().parents[1]/'outputs'/f'opt-{N}.json').write_text(json.dumps(r,indent=2))
        print(json.dumps({k:v for k,v in r.items() if k!='history'}),flush=True)
