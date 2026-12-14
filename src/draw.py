"""Rebuild the single-column mechanism figure."""
import json
import csv
from pathlib import Path
from fractions import Fraction as Q
from math import ceil
from statistics import median
from collections import Counter
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from scipy.special import digamma
from scipy.optimize import brentq
import numpy as np

BASE = Path(__file__).resolve().parents[1]
HERE=BASE/"checks"
D=BASE/"pep/data"
FIG=BASE/"figures"
FIG.mkdir(exist_ok=True)
for font in Path('/System/Library/Fonts/Supplemental').glob('Times New Roman*.ttf'):
    fm.fontManager.addfont(font)
FONT='Times New Roman' if any(f.name=='Times New Roman' for f in fm.fontManager.ttflist) else 'DejaVu Serif'
for style in ['normal','italic']:
    fp = fm.FontProperties(family=FONT,style=style)
    fm.findfont(fp, fallback_to_default=False)
ink='#162735'
slate='#526573'
blue='#155B89'
teal='#007971'
orange='#B84C23'
light='#d8e0e4'
mpl.rcParams.update({
    'font.family': FONT, 'font.size': 8.1, 'axes.labelsize': 8.8, 'axes.labelpad': 2,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.58,
    'axes.labelcolor': ink,'text.color':ink,'axes.edgecolor':ink,
    'xtick.color':ink,'ytick.color':ink,'xtick.major.width':.55,'ytick.major.width':.55,
    'xtick.major.pad':2.3,'ytick.major.pad':2,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'xtick.direction':'out','ytick.direction':'out','legend.frameon':False,
    'mathtext.cal':FONT+':italic','mathtext.fontset':'custom','mathtext.rm':FONT,'mathtext.it':FONT+':italic',
    'mathtext.bf':FONT+':bold','svg.fonttype':'path','svg.hashsalt':'pe-section-6',
    'figure.facecolor':'white','savefig.facecolor':'white','figure.dpi':150,
    'lines.dash_capstyle':'butt','lines.solid_capstyle':'round',
    'pdf.fonttype':42,'ps.fonttype':42,
})
def load(name):
    return json.loads((D/(name+'.json')).read_text())

def save_csv(file,rows):
    with (HERE/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def save(fig,stem):
    fig.savefig(FIG/(stem+'.pdf'),format='pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def frame(height):
    return plt.figure(figsize=(3.25,height/72))
def axis(fig,bottom,top):
    H=fig.get_size_inches()[1]*72
    ax=fig.add_axes((39/234,bottom/H,187/234,(top-bottom)/H))
    ax.tick_params(axis='x',which='minor',bottom=False)
    return ax
def title(fig,y,letter,caption):
    H=fig.get_size_inches()[1]*72
    fig.text(3.5/234,y/H,letter,fontsize=11.25,weight='bold',va='baseline')
    fig.text(20/234,y/H,caption,fontsize=9.4,weight='bold',va='baseline')
def rule(ax,levels):
    for level in levels: ax.axhline(level,color=light,lw=.45,zorder=0)
def lower_label(ratio,digits):
    v=int(ratio*100*10**digits)
    return f'{v/10**digits:.{digits}f}%'

def endpoint(n):
    def f(a):
        T=n+1+a
        root=np.hypot(T,1)
        q=(1+1/(root+T))/2
        H=T/(2*root)*(digamma(n+q)-digamma(q)+digamma(n+a+q+1)-digamma(a+q+1))
        return (a*a+a*(1+a)**2/n)*H-1
    return brentq(f,0,1)

def figure1():
    bounds=load('finite_gain_bounds')['rows']
    ns=[r['N'] for r in bounds]
    ratios=[Q(r['lower'])/Q(r['upper']) for r in bounds]
    for b in bounds:
        assert float(b['lower'])<=endpoint(b['N'])<=float(b['endpoint_upper'])
    assert all(Q(b['upper'])<Q(a['lower']) for a,b in zip(bounds,bounds[1:]))

    save_csv('certified_retention.csv',[dict(N=r['N'],lower=r['lower'],upper=r['upper'],
         certified_percent=float(100*v),conservative_label=lower_label(v,d))
         for r,v,d in zip(bounds,ratios,[2,2,2,2,3,3])])
    high=np.array([float(b['upper']) for b in bounds])
    low=np.array([float(b['lower']) for b in bounds])
    estimate=sorted((json.loads(p.read_text()) for p in D.glob('opt-*.json')),key=lambda r:r['N'])
    assert [r['N'] for r in estimate]==[2,5,10,20,40]
    fig=frame(280)
    title(fig,267,'a','Extrapolation along the full trajectory')
    ax=axis(fig,157,256)
    ax.set_xscale('log')
    ax.set(xlim=(1.50,1.75e6),ylim=(0,1.065),yticks=[0,.25,.5,.75,1],
           yticklabels=['0','0.25','0.50','0.75','1.00'],
           ylabel='Gain (GD steps)',xlabel='Gradient calls, $N$')
    ax.set_xticks([2,10,100,1e3,1e4,1e5,1e6],['2','10','100','1k','10k','100k','1M'])
    ax.minorticks_off()
    grid=np.unique(np.rint(np.geomspace(2,1000000,364)).astype(int))
    scalar=2*grid/(np.hypot(grid+1,2*np.sqrt(grid))+grid+1)
    ax.plot(grid,scalar,lw=1.13,color=slate,ls=(0,(3.6,2.15)))
    ax.plot(grid,[endpoint(n) for n in grid],color=orange,lw=1.25)
    ax.vlines(ns,low,high,color=blue,lw=1.1,zorder=3)
    ax.plot(ns,high,ls='none',marker='_',ms=6.4,mew=1.5,color=blue,zorder=4)
    ax.plot([r['N'] for r in estimate],[r['gain_opt_numerical'] for r in estimate],ls='none',
            marker='o',ms=3.85,mfc='white',mew=.95,mec=orange,zorder=5)
    ax.text(27000,.847,'Optimum in one dimension',color=slate,ha='center',fontsize=8.25)
    ax.annotate('Upper bounds',xy=(320,high[1]+.018),xytext=(2300,.585),color=blue,
                fontsize=8.2,arrowprops=dict(arrowstyle='-',color=blue,lw=.65,shrinkA=1,shrinkB=1.4))
    ax.annotate('Huber endpoint',xy=(85,endpoint(85)-.02),xytext=(20,.117),
                fontsize=8.35,color=orange,arrowprops=dict(arrowstyle='-',lw=.6,color=orange,shrinkA=2,shrinkB=1.5))
    ax.annotate('PEP estimates',xy=(5,.481),xytext=(17,.65),fontsize=8.05,color=orange,
                arrowprops=dict(arrowstyle='-',color=orange,lw=.58,shrinkA=1,shrinkB=2))
    title(fig,114,'b','Extrapolation over two steps')
    ax=axis(fig,27,104)
    paired=load('mechanism_two_step_pep')['rows']
    budgets=[r['N'] for r in paired]
    ax.set(xlim=(1.68,8.36),ylim=(0,1.84),xticks=budgets,
           ylabel='Gain (GD steps)',xlabel='Gradient calls, $N$',yticks=[0,.4,.8,1.2,1.6],yticklabels=['0','0.4','0.8','1.2','1.6'])
    ax.axhline(1.,color=slate,ls=(0,(3,2)),lw=.8)
    ax.text(1.93,1.085,'Full-record bound',color=slate,fontsize=8.0)
    ax.plot(budgets,[.2*n for n in budgets],color=blue,lw=1.35)
    ax.plot(budgets,[.4]*4,color=orange,lw=1.05,ls=(0,(1.7,1.1)))
    for arm,marker,mfc,mec,ms in [('terminal','s','white',orange,5.5),('feedback','o',blue,blue,3.25)]:
        gain=np.array([1/r['results'][arm]['gradient_norm']-1-r['N'] for r in paired])
        theory=.4 if arm=='terminal' else np.array(budgets)/5
        assert max(abs(gain-theory))<2.1e-7
        ax.plot(budgets,gain,ls='none',marker=marker,mfc=mfc,mec=mec,ms=ms,mew=.95,zorder=5)
    ax.annotate('Periodic feedback',xy=(5.98,1.245),xytext=(5.0,1.59),color=blue,ha='center',fontsize=8.3,
                arrowprops=dict(arrowstyle='-',lw=.63,color=blue,shrinkA=2,shrinkB=1.2))
    ax.vlines(6,0,1.2,color='#a2bac8',lw=.7,ls=(0,(2,2)),zorder=.1)
    ax.text(6.25,1.102,'1.2',ha='left',color=blue,fontsize=8.2)
    ax.text(4.15,.113,'Last pair only',ha='center',color=orange,fontsize=8.3)
    save(fig,'fig1-mechanism')
if __name__=='__main__': figure1()
