from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np,os
out=Path(os.getenv("STUDY_OUT","extension"))
s=pd.read_csv(out/"summary.csv",dtype={"mode":str}).set_index(["phase","mode"])
dest=Path("report_plots");dest.mkdir(exist_ok=True)
chosen=__import__('json').loads((out/'selection.json').read_text())['selected']
colors=['#006b78','#a54112']
def fig():
    f,ax=plt.subplots(figsize=(4.4,2.85),layout="constrained")
    ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True)
    return f,ax
def save(i):
    ax.legend(fontsize=8,loc="best",framealpha=.95)
    f.savefig(dest/f"fig{i}.png",dpi=300);plt.close(f)
labels=['20','40','80','160','320','exact']
for i,metric,ylabel in [(6,'recall','Recall@10 (%)'),(7,'mean_ms','Mean latency (ms)')]:
    f,ax=fig()
    for j,phase in enumerate(['tune','test']):
        g=s.loc[phase].loc[labels]
        k=100 if i==6 else 1
        ax.errorbar(np.arange(6)+.09*(j-.5),g[metric+'_mean']*k,yerr=g[metric+'_std']*k,capsize=3,fmt=['o','s'][j],color=colors[j],label=['Tuning','Held out'][j])
    if i==6:ax.axhline(95,color='#474747',ls='--',lw=1,label='95% target')
    ax.set(xticks=range(6),xticklabels=labels,xlabel='Search effort (ef) or exact search',ylabel=ylabel)
    save(i)
for i,metric,ylabel in [(8,'qps','Queries per second'),(9,'p95_ms','Mean trial P95 (ms)')]:
    f,ax=fig()
    labels=list(dict.fromkeys(['40',chosen,'exact']))
    for j,phase in enumerate(['test','load']):
        g=s.loc[phase].loc[labels]
        ax.bar(np.arange(len(labels))+.35*(j-.5),g[metric+'_mean'],width=.34,yerr=g[metric+'_std'],capsize=3,color=colors[j],label=['1 client','4 clients'][j])
    ax.set(xticks=range(len(labels)),xticklabels=['ef '+v if v!='exact' else 'Exact' for v in labels],ylabel=ylabel)
    ax.set_ylim(0,ax.get_ylim()[1]*1.25);save(i)
print("Saved report_plots/fig6.png through fig9.png")
