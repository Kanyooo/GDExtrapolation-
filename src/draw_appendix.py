"""Single-column illustrations of the record, periodic coefficients and integer savings."""
from draw import *
from shutil import copy2
from collections import defaultdict
import numpy as np
def source(path):
    with path.open() as f: return list(csv.DictReader(f))
def output(fig,name):
    save(fig,name)

def axes(fig,b,t,l=35,r=225):
    H=fig.get_size_inches()[1]*72
    ax=fig.add_axes((l/234,b/H,(r-l)/234,(t-b)/H))
    ax.minorticks_off()
    return ax
def record():
    fig=frame(217)
    title(fig,204,'a','Identical observations at all four queries')
    def hub(x):
        return np.where(np.abs(x)<1,x*x/2,np.abs(x)-.5)
    u=np.linspace(-8,-3,601)
    t=np.arange(-3,1)
    ax=axes(fig,125,193,l=32)
    ax.set(xlim=(-8,.2),ylim=(-.32,6.05),ylabel='Value / $g^2$',yticks=[0,2,4,6])
    ax.set_xticks(range(-8,1))
    ax.tick_params(labelbottom=False)
    ax.plot(u,hub(u+6),color=blue,lw=1.35)
    ax.plot(u,hub(u+4)+2,color=orange,ls=(0,(3,1.4)),lw=1.35)
    ax.plot(t,hub(t+6),color=ink,lw=1.25,marker='o',ms=3.6,zorder=5)
    for x,y,col,s in [(-6,0,blue,'$f_1$'),(-4,2,orange,'$f_2$')]:
        ax.plot(x,y,marker='o',ms=3.7,mfc='white',mec=col,mew=.9,zorder=4)
    ax.text(-7.13,1.15,'$f_1$',color=blue,fontsize=9.3)
    ax.text(-5.69,3.82,'$f_2$',color=orange,fontsize=9.3)
    ax.text(-3.36,3.28,'$x_3$',fontsize=8.3)
    ax.text(-.57,4.1,'$x_0$',fontsize=8.3)
    ax.annotate('Shared branch',(-1.92,3.62),xytext=(-4.7,5.25),ha='left',fontsize=8.1,
                arrowprops=dict(arrowstyle='-',color=slate,shrinkA=2.1,shrinkB=3,lw=.6))
    title(fig,103,'b','Disjoint regions of small gradient')
    ax=axes(fig,26,90,l=32)
    ax.set(xlim=(-8,.2),ylim=(-1.39,1.42),yticks=[-1,0,1],xlabel='Position, $x/g$',ylabel='Derivative / $g$')
    ax.set_xticks(range(-8,1))
    ax.axvspan(-7,-5,color=blue,alpha=.102,ec='none')
    ax.axvspan(-5,-3,color=orange,alpha=.10,ec='none')
    ax.axhline(0,color='#9dabb5',lw=.55)
    ax.axvline(-5,color=slate,ls=(0,(2.5,1.7)),lw=.65)
    ax.plot(u,np.clip(u+6,-1,1),color=blue,lw=1.3,zorder=4)
    ax.plot(u,np.clip(u+4,-1,1),color=orange,ls=(0,(3,1.4)),lw=1.35,zorder=5)
    ax.plot(t,np.ones_like(t),color=ink,lw=1.25,marker='o',ms=3.6,zorder=6)
    ax.plot([-5],[1],marker='o',ms=3.8,mfc=blue,mec=blue,mew=.9,zorder=6)
    ax.plot([-5],[-1],marker='o',ms=3.8,mfc=orange,mec=orange,mew=.9,zorder=6)
    ax.text(-6.82,.46,"$f_1^{\\prime}$",color=blue,fontsize=9)
    ax.text(-4.81,.46,"$f_2^{\\prime}$",color=orange,fontsize=9)
    ax.text(-2.79,-.68,'Same derivatives',fontsize=8.15,color=ink)
    output(fig,'fig2-record')
def periods():
    rows=source(D.parents[1]/'checks/periods.csv')
    T=defaultdict(dict)
    for row in rows:
        key=tuple(row[k] for k in ['task','seed','h'])
        T[key][(row['arm'],int(row['k']))]=float(row['reduction_pct'])
    k_list=[2,4,8,16,32]
    assert len(T)==120
    fig=frame(147)
    ax=axes(fig,28,141,l=37,r=225)
    ax.set_yscale('log')
    ax.set(xlim=(-.16,4.18),ylim=(.39,89),xlabel='Period, $k$',ylabel='Reduction ratio, $R_k / R_{32}$')
    ax.set_xticks(range(5),[str(k) for k in k_list])
    ax.set_yticks([.5,1,2,4,8,16,32,64],['0.5','1','2','4','8','16','32','64'])
    ax.minorticks_off()
    ax.axhline(1,color=slate,ls=(0,(2.6,2.1)),lw=.75,zorder=-1)
    for arm,color,marker in [('period',blue,'o'),('common',orange,'s')]:
        z=np.array([[q[(arm,k)]/q[(arm,32)] for k in k_list] for q in T.values()])
        assert np.min(z)>0 and (np.diff(z,axis=1)*(-1 if arm=='period' else 1)>0).all()
        m=np.median(z,axis=0)
        print(arm,'median ratios',m)
        x=np.arange(5)
        ax.fill_between(x,z.min(0),z.max(0),color=color,alpha=.14,linewidth=0)
        for x0,bot,top in zip(x,z.min(0),z.max(0)): ax.vlines(x0,bot,top,lw=.85,color=color)
        ax.plot(x,m,lw=1.18,marker=marker,ms=(3.75 if arm=='period' else 3.65),mec=color,mew=.88,
                mfc=(color if arm=='period' else 'white'),color=color)
    ax.text(1.90,36,'Period-specific $c_{h,k}$',color=blue,fontsize=8.5)
    ax.annotate('',(1.36,14.8),(1.88,39),arrowprops=dict(arrowstyle='-',lw=.68,color=blue))
    ax.text(.14,.48,'Common $c_{h,32}$',color=orange,fontsize=8.5)
    ax.text(.0,1.47,'Parity with $k=32$',fontsize=7.9,color=slate)
    output(fig,'fig3-period')
def windows():
    rows=[v for v in source(HERE/'threshold.csv') if v['h']=='1.9']
    assert len(rows)==1200
    X=np.arange(2,161,2)
    def series(name):return np.array([[float(r[name]) for r in rows if int(r['W'])==i] for i in X])
    assert (series('rule_same')>0).all() and (series('terminal_pair_same')>0).all()
    assert (series('terminal_pair_calls')==0).all()
    assert (series('rule_calls')==2*(X[:,None]>=154)).all()
    fig=frame(250)
    title(fig,238,'a','Gradient reduction at the same budget')
    ax=axes(fig,141,226,l=37)
    ax.set(xlim=(0,162),ylim=(-.065,1.65),yticks=[0,.5,1,1.5],yticklabels=['0','0.5','1.0','1.5'],
        xticks=[2,40,80,120,160],xlabel='Calls after warm-up, $W$',ylabel='Reduction (%)')
    def trace(ax,x,z,col,mark='',every=None,ls='-'):
        ax.fill_between(x,z.min(1),z.max(1),color=col,alpha=.152,linewidth=0)
        ax.plot(x,np.median(z,axis=1),color=col,lw=1.18,marker=mark,ms=3.45,markevery=every,ls=ls)
    trace(ax,X,series('rule_same'),blue,'o',[19,79])
    trace(ax,X,series('terminal_pair_same'),orange,'s',[19,79],ls=(0,(2.8,1.25)))
    ax.text(52,1.32,'Periodic feedback',color=blue,fontsize=8.3)
    ax.text(82,.175,'Last pair only',color=orange,fontsize=8.3)
    title(fig,101,'b','Margin one pair before the target budget')
    ax=axes(fig,28,90,l=37)
    ax.set(xlim=(145.35,160.7),ylim=(-.079,.081),xlabel='Target calls after warm-up, $W$',ylabel='Margin (%)')
    ax.set_xticks(range(146,161,2))
    ax.set_yticks([-.06,-.03,0,.03,.06],['−0.06','−0.03','0','0.03','0.06'])
    ax.axhline(0,color=slate,lw=.75,ls=(0,(3,1.75)))
    z=series('rule_before')[-8:];x=X[-8:]
    ax.axvspan(153,161,color=teal,alpha=.055,ec='none')
    trace(ax,x,z,blue,'o')
    ax.vlines(x,z.min(1),z.max(1),color=blue,lw=.7,zorder=4)
    ax.text(145.85,.048,'Too early',color=slate,fontsize=8.1)
    ax.text(154.12,-.048,'Two calls saved',color=teal,fontsize=8.1)
    output(fig,'fig4-threshold')

def noise():
    fig=frame(249)
    title(fig,237,'a','Effect of the gradient budget')
    title(fig,102,'b','Stationary error across step sizes')
    a=axes(fig,141,225,l=36)
    b=axes(fig,27,91,l=36)
    rows=source(BASE/'noise/moments.csv')
    vals={(float(r['h']),int(r['N']),r['statistic']):float(r['estimate']) for r in rows if float(r['sigma'])==.01}
    assert max(float(r['standard_error'])/float(r['estimate']) for r in rows)<.0014
    for r in rows:
        h=float(r['h']);sigma=float(r['sigma']);N=int(r['N']);c=1.2
        if r['statistic']=='pe':
            q=1-c+c*(1-h)**2
            S=(c*h)**2*(1+(1-h)**2)/(1-q**2)
        else:
            v=h if r['statistic']=='sgd' else c*h
            q=(1-v)**2;S=v/(2-v)
        assert abs((q**N+(1-q**N)*S*sigma**2)/float(r['exact'])-1)<1e-11
    for ax in (a,b):
        ax.axhline(1,color=slate,lw=.72,ls=(0,(3,1.9)),zorder=0)
        ax.set_yticks([0,.5,1,1.5],['0','0.5','1','1.5'])
    N=np.arange(4,15,2)
    x=np.linspace(.025,1.64,500)
    f=lambda q,s: q**N+1e-4*(1-q**N)*s
    sf=1.2*x*(1+(1-x)**2)/((2-x)*(2-1.2*x*(2-x)))
    for key,den,v,col,marker in [('sgd',f(.25,1/3),x/(2-x),blue,'o'),('matched',f(.16,3/7),1.2*x/(2-1.2*x),orange,'s')]:
        y=f(.1,5/11)/den
        a.plot(N,y,color=col,lw=1.15,marker='.',ms=3.2)
        a.plot(N[:4],[vals[.5,n,'pe']/vals[.5,n,key] for n in N[:4]],marker=marker,ms=3.85,ls='none',mfc='white',mec=col,mew=1,zorder=4)
        b.plot(x,sf/v,color=col,lw=1.22)
        b.plot([.5,1.,1.25],[vals[h,40,'pe']/vals[h,40,key] for h in [.5,1.,1.25]],marker=marker,ms=3.93,ls='none',mfc='white',mec=col,mew=1,zorder=4)
    a.set(xlabel='Gradient calls, $N$',xlim=(3.55,14.26),xticks=N,ylim=(-.05,1.52),ylabel='Error ratio')
    a.text(4.08,1.18,r'$h=0.5$, $\sigma=0.01$',fontsize=8.2)
    a.annotate('vs. SGD at $ch$',xy=(11.28,1.04),xytext=(13.95,.56),ha='right',color=orange,arrowprops=dict(arrowstyle='-',color=orange,lw=.62),fontsize=8.15)
    a.annotate('vs. SGD at $h$',xy=(7.12,.565),xytext=(8,.127),color=blue,arrowprops=dict(arrowstyle='-',color=blue,lw=.62),fontsize=8.2)
    b.set(xlim=(0,1.67),ylim=(0,1.69),xticks=[0,.5,1,1.25,1.6],xticklabels=['0','0.5','1','1.25','1.6'],xlabel='Normalized step size, $h$',ylabel='Stationary ratio')
    b.text(.042,1.47,'vs. SGD at $h$',fontsize=8.1,color=blue)
    b.text(.44,.51,'vs. SGD at $ch$',fontsize=8.1,color=orange)
    b.annotate('',xy=(1.,.94),xytext=(.855,.715),arrowprops=dict(arrowstyle='-',lw=.65,color=orange))
    output(fig,'fig5-noise')

if __name__=='__main__':
    record();periods();windows();noise()

