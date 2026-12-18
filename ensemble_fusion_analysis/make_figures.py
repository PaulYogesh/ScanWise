import csv
from pathlib import Path
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent; F=H/'figures';F.mkdir(exist_ok=True)
with (H/'results/budget_curve.csv').open() as f: rows=list(csv.DictReader(f))
choices=['micronet_s11','random_s11','micronet_ensemble','B_median_pixel','E_acquisition_experts','F_equal_view_pixel']
colors=['#626262','#b76522','#4c7ea8','#1f7e54','#9b4e82','#c59b24']
fig,ax=plt.subplots(figsize=(8,5))
for name,c in zip(choices,colors):
    q=sorted([r for r in rows if r['estimator']==name],key=lambda r:int(r['k']))
    x=[float(r['cost_he_per_roi']) for r in q]; y=[float(r['disagreement_mae_pp']) for r in q]
    ax.plot(x,y,'o-',label=name.replace('_',' '),color=c,linewidth=1.8)
    if name in ('B_median_pixel','E_acquisition_experts'):
        ax.fill_between(x,[float(r['random_min_pp']) for r in q],[float(r['random_max_pp']) for r in q],color=c,alpha=.09)
ax.axhline(6.6363811493,color='gray',linestyle=':',linewidth=1,label='single MicroNet low-only')
ax.set(xlabel='Official proxy cost (high-view equivalents per ROI)',ylabel='Macro fraction MAE (percentage points)',title='Frozen ranking, matched estimators')
ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(F/'cost_error_curves.png',dpi=180);plt.close(fig)

with (H/'results/complementarity.csv').open() as f: comp=list(csv.DictReader(f))
q=[r for r in comp if r['specimen']=='ALL'];fig,ax=plt.subplots(figsize=(6,4))
labels=['Low BSE','High BSE'];x=range(2)
for j,(key,label,color) in enumerate([('best_single_macro_mae_pp','Best fixed single','#4477aa'),('oracle_best_model_mae_pp','Oracle model choice','#cc6677'),('oracle_convex_hull_mae_pp','Oracle convex hull','#228833')]):
    ax.bar([i+(j-1)*.23 for i in x],[float(r[key]) for r in q],width=.22,label=label,color=color)
ax.set_xticks(list(x),labels);ax.set_ylabel('Macro fraction MAE (pp)');ax.set_title('Complementarity bounds use held-out masks');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(F/'oracle_bounds.png',dpi=180);plt.close(fig)
