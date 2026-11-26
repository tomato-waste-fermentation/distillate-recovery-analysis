"""Run with Python 3, numpy, scipy, matplotlib and scikit-learn 1.8.0."""
from pathlib import Path
import csv
import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import chi2
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / 'runs.csv').open() as stream:
    rows = list(csv.DictReader(stream))
x = np.array([[float(r['yeast_g']), float(r['duration_h'])] for r in rows])
y = np.array([float(r['recovery_pct']) for r in rows])
a, b = ((x - [15, 64]) / [5, 8]).T
design = np.column_stack([np.ones(len(y)), a, b, a*b, a*a, b*b])
pred = np.empty((len(y), 4))
outside = np.zeros(len(y), dtype=bool)
levels = sorted(set(map(tuple, x)), key=lambda z: (z[1], z[0]))
for level in levels:
    test = (x == level).all(axis=1)
    train = ~test
    hull = ConvexHull(x[train]).equations
    outside[test] = np.max(hull[:, :2] @ level + hull[:, 2]) > 1e-8
    for j, ncols in enumerate([1, 3, 6]):
        matrix = design[:, :ncols]
        coef = np.linalg.lstsq(matrix[train], y[train], rcond=None)[0]
        pred[test, j] = matrix[test] @ coef
    forest = RandomForestRegressor(n_estimators=1000, max_depth=3, random_state=2026)
    forest.fit(x[train], y[train])
    pred[test, 3] = forest.predict(x[test])
error = pred - y[:, None]
for label, mask in [('All', np.ones(len(y), bool)), ('Retained hull', ~outside), ('Outside hull', outside)]:
    print(label, np.sqrt(np.mean(error[mask]**2, axis=0)).round(4))
print('SSE share outside', (np.sum(error[outside]**2, axis=0)/np.sum(error**2, axis=0)).round(4))
print('Pure error SD interval', np.sqrt(.232 / chi2.ppf([.975, .025], 4)))
fig, axes = plt.subplots(1, 2, figsize=(7.05, 4.15), sharey=True)
plt.rcParams['pdf.fonttype'] = 42
for ax, group, title in zip(axes, [False, True], ['A   Within training hull','B   Outside training hull']):
    group_levels = [z for z in levels if outside[(x == z).all(axis=1)][0] == group]
    for i, level in enumerate(group_levels):
        mask = (x == level).all(axis=1)
        means = error[mask, 1:].mean(axis=0)
        for val, offset, marker, color in zip(means, [-.12,0,.12], ['o','s','^'], ['#145477','#b24d24','#477753']):
            ax.scatter(i+offset, val, s=36, marker=marker, color=color, zorder=3)
    ax.axhline(0, color='#343d44', linewidth=.8)
    ax.set_xticks(range(len(group_levels)), [f'{z[0]:g} g\n{z[1]:g} h' for z in group_levels], fontsize=8)
    ax.set_title(title, loc='left', fontsize=10, fontweight='bold')
    ax.set_xlim(-.48,len(group_levels)-.52)
    ax.grid(axis='y', alpha=.20)
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Prediction minus observed mean (pp)',fontsize=9)
for marker,color,label in zip(['o','s','^'],['#145477','#b24d24','#477753'],['Linear','Quadratic','Random forest']):
    axes[0].scatter([],[],marker=marker,color=color,label=label)
fig.legend(loc='lower center',ncol=3,frameon=False)
fig.subplots_adjust(bottom=.22, wspace=.14, left=.10,right=.98,top=.91)
output = root / 'figures'
output.mkdir(exist_ok=True)
fig.savefig(output/'fold-geometry.pdf',metadata={'Author':''})
