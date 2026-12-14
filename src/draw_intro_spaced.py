"""Reproduce the introduction figure using NumPy, Matplotlib and Times New Roman."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
halo=[pe.withStroke(linewidth=1.8,foreground='white')]
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
for p in Path('/System/Library/Fonts/Supplemental').glob('Times New Roman*.ttf'):
    fm.fontManager.addfont(p)
font='Times New Roman' if any(f.name=='Times New Roman' for f in fm.fontManager.ttflist) else 'DejaVu Serif'
fm.findfont(font,fallback_to_default=False)
ink,blue,orange,slate='#162735','#155B89','#B84C23','#526573'
mpl.rcParams.update({'font.family':font,'font.size':8.1,'mathtext.fontset':'custom',
    'mathtext.rm':font,'mathtext.cal':font+':italic','mathtext.it':font+':italic','mathtext.bf':font+':bold',
    'pdf.fonttype':42,'ps.fonttype':42,'text.color':ink,'lines.solid_capstyle':'round'})
q,h,c=.1,1.80,1.65
x0=np.array([-2.04,1.3])
def run(x,n):
    pts=[x]
    for _ in range(n):
        u,v=pts[-1]
        pts.append(pts[-1]-h*np.array([np.clip(u,-q,q),v]))
    return np.array(pts)
def block(x,k):
    p=run(x,k)
    y=x+c*(p[-1]-x)
    assert np.allclose(y-p[-1],(c-1)*(p[-1]-x))
    return p,y
gd,z=block(x0,6)
fig=plt.figure(figsize=(3.25,127/72))
def label(pt,s,dx,dy,col=ink,align='center'):
    ax.annotate(s,pt,xytext=(dx,dy),textcoords='offset points',ha=align,va='center',color=col,fontsize=8.6,zorder=9,path_effects=halo)
def dot(pt,col,r=3,fill=True):
    ax.plot(*pt,'o',ms=r,mfc=col if fill else 'white',mec=col,mew=.7,zorder=6)
def draw(p,y):
    ax.plot(*p[[0,-1]].T,color=slate,lw=.65,ls=(0,(2,1.7)),zorder=2)
    ax.plot(*p.T,color=blue,lw=1.24,zorder=3)
    for v in p[1:]: dot(v,blue,2.65)
    ax.plot(*np.array([p[-1],y]).T,color=orange,lw=1.35,zorder=4)
    dot(y,orange,3.6,False)
for i,title in enumerate(['Terminal extrapolation','Periodic extrapolation']):
    left=1+i*121
    fig.text(left/234,116/127,'ab'[i],fontsize=10.2,weight='bold')
    fig.text((left+12)/234,116/127,title,fontsize=9.05,weight='bold')
    ax=fig.add_axes([left/234,17/127,111/234,94/127])
    ax.set(xlim=(-2.18,.44),ylim=(-1.26,1.48))
    ax.axis('off')
    u,v=np.meshgrid(np.linspace(-2.2,.6,320),np.linspace(-1.4,2.6,320))
    f=np.where(abs(u)<=q,u*u/2,q*(abs(u)-q/2))+v*v/2
    ax.contour(u,v,f,levels=[.02,.065,.13,.2,.3,.45,.65,.9],colors=['#dee6ea'],linewidths=.48)
    ax.plot(0,0,marker='*',ms=6.3,color=ink,mew=.25,zorder=6)
    label((0,0),r'$x_\star$',10,0)
    dot(x0,blue,3.4)
    label(x0,r'$x_0$',10,0)
    if not i:
        draw(gd,z)
        label(gd[-1],r'$x_6$',2,10,blue)
        label(z,r'$z_c$',0,-9,orange)
    else:
        x=x0
        for j in range(1,4):
            p,x=block(x,2)
            draw(p,x)
            if j==1:
                assert np.allclose(gd[:3],p)
                label(p[-1],r'$v_1$',5,10,blue)
                ax.annotate(r'Next query at $y_1$',x,xytext=(-.53,1.15),color=slate,ha='center',va='center',fontsize=8.1,path_effects=halo,arrowprops=dict(arrowstyle='->',lw=.68,color=slate,shrinkB=3.5,connectionstyle='arc3,rad=.24'))
            else:
                label(p[-1],rf'$v_{j}$',0,8.7,blue)
                label(x,rf'$y_{j}$',4,9,orange)
handles=[Line2D([],[],color=blue,lw=1.24,marker='o',ms=2.6),Line2D([],[],color=orange,lw=1.35,marker='o',ms=3.5,mfc='white',mew=.8),Line2D([],[],color=slate,lw=.75,ls=(0,(2,1.7)))]
fig.legend(handles,['GD step','Extrapolation','Block displacement'],loc='lower center',bbox_to_anchor=(.5,.007),ncol=3,frameon=False,columnspacing=1.5,handlelength=1.75,handletextpad=.5,borderaxespad=0,borderpad=.2)
out=Path(__file__).resolve().parents[1]/'figures'
out.mkdir(exist_ok=True)
for ext in ['pdf','png']:
    fig.savefig(out/('fig0-intro-spaced.'+ext),dpi=400)
