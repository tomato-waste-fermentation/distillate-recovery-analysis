"""Contrast-specific versus region-average design, on the candidate grid."""
from pathlib import Path
import numpy as np
from scipy.stats import f
from scipy.optimize import minimize
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = np.genfromtxt(root / 'runs.csv', delimiter=',', names=True, encoding='utf8', dtype=None)
def features(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.stack((np.ones_like(a), a, b, a*b, a*a, b*b), axis=-1)
a = (data['yeast_g'] - 15) / 5
b = (data['duration_h'] - 64) / 8
matrix = features(a,b)
response = data['recovery_pct']
V = np.linalg.inv(matrix.T @ matrix)
coef = np.linalg.lstsq(matrix,response,rcond=None)[0]
sd = response[(a==0)&(b==0)].std(ddof=1)
radius = np.sqrt(6 * f.ppf(.95,6,4))
grid = np.arange(-80,81) / 40
A,B = np.meshgrid(grid,grid)
inside = np.abs(A)+np.abs(B) <= 2+1e-12
points = np.column_stack((A[inside], B[inside]))
F = features(*points.T)
moment = (F.T @ F) / len(F)
def bound(z, penalty):
    phi = features(*z)
    return phi @ coef - penalty * sd * np.sqrt(phi @ V @ phi)
constraints = [{'type':'ineq','fun':lambda z,i=i,j=j: 2-i*z[0]-j*z[1]}
               for i in [-1,1] for j in [-1,1]]
for penalty in [0, radius]:
    starts = [(0,0), *set(zip(a,b)), points[np.argmax(F@coef-penalty*sd*np.sqrt(((F@V)*F).sum(axis=1)))]]
    fits = [minimize(lambda z: -bound(z,penalty), z, constraints=constraints,
                     method='SLSQP',options={'ftol':1e-12}) for z in starts]
    best = min((fit for fit in fits if fit.success),key=lambda fit: fit.fun)
    print('Optimum',best.x*[5,8]+[15,64],-best.fun)
v = features(1,1) - features(0,2)
def gains(inv):
    projected = F @ inv
    denom = 1 + (projected * F).sum(axis=1)
    return ((projected @ moment)*projected).sum(axis=1)/denom, (projected@v)**2/denom
global_gain, contrast_gain = gains(V)
base = np.trace(moment@V)
local = v@V@v
for i in [np.argmax(contrast_gain), np.argmin(((points-[1,1])**2).sum(axis=1))]:
    print('Design comparison',points[i]*[5,8]+[15,64], 100*global_gain[i]/base,100*contrast_gain[i]/local)
print('Contrast, SE',v@coef,sd*np.sqrt(local))
working = V.copy()
for k in range(3):
    g,_ = gains(working)
    tied = np.flatnonzero(np.isclose(g,g.max(),atol=1e-13,rtol=0))
    # Prioritize longer duration, then higher yeast mass among numerical ties.
    i = max(tied, key=lambda j:(points[j,1],points[j,0]))
    vf = working @ F[i]
    working -= np.outer(vf,vf)/(1+F[i]@vf)
    print('Regional design',points[i]*[5,8]+[15,64],100*(1-np.trace(moment@working)/base))
fig, axes = plt.subplots(1,2,figsize=(7.05,3.65),layout='constrained',sharey=True)
for ax, gain, scale, title in zip(axes,[global_gain,contrast_gain],[base,local],['A   Mean over the design region','B   Contrast between leading settings']):
    field=np.full(A.shape,np.nan)
    field[inside]=100*gain/scale
    artist=ax.contourf(15+5*A,64+8*B,field, levels=12,cmap='cividis',corner_mask=False)
    ax.plot([5,15,25,15,5],[64,80,64,48,64],color='#263746',lw=.85)
    ax.scatter(data['yeast_g'],data['duration_h'],s=15,color='white',edgecolor='black',lw=.7)
    ax.set_title(title,fontsize=9,fontweight='bold',loc='left')
    ax.set_xlabel('Yeast mass (g)',fontsize=9)
    ax.set_yticks([48,56,64,72,80])
    ax.spines[['top','right']].set_visible(False)
    bar=fig.colorbar(artist,ax=ax,location='bottom',shrink=.92,aspect=32,pad=.12)
    bar.set_label('One-run variance reduction (%)',fontsize=8)
    bar.ax.tick_params(labelsize=7)
axes[0].set_ylabel('Duration (h)',fontsize=9)
output = root / 'figures'
output.mkdir(exist_ok=True)
fig.savefig(output/'design-objectives.pdf',metadata={'Author':''})
