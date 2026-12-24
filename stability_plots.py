from pathlib import Path
import csv,os
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
out=Path("report_plots");out.mkdir(exist_ok=True)
src=Path(os.environ.get("STUDY_OUT","extension"))/"stability"
with (src/"paired_resampling.csv").open() as f:
    freq=sorted(csv.DictReader(f),key=lambda x: -int(x["wins"]))
fig,ax=plt.subplots(figsize=(4.5,2.65),layout="constrained")
for i,row in enumerate(freq):
    v=float(row["share"])*100
    ax.barh(i,v,height=.62,color="#115e68" if i==0 else "#627f9c")
    ax.text(v+.6,i,f"{v:.1f}%",va="center",fontsize=10)
ax.set(yticks=range(6),yticklabels=["Exact" if r["mode"]=="exact" else "ef "+r["mode"] for r in freq],xlim=(0,51),xlabel="Share of 3,125 paired resamples (%)")
ax.invert_yaxis();ax.set_axisbelow(True);ax.grid(axis="x",alpha=.25)
ax.spines[["top","right"]].set_visible(False)
fig.savefig(out/"fig10.png",dpi=360);plt.close(fig)
fig,ax=plt.subplots(figsize=(4.6,4.2))
fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
def box(x,y,w,h,text,strong=False):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=.006,rounding_size=.013",fc="#115e68" if strong else "#f3f7fa",ec="#115e68",lw=1))
    ax.text(x,y,text,ha="center",va="center",color="white" if strong else "#152f46",fontsize=10.1,fontweight="bold" if strong else "normal")
def link(x,y,u,v):
    ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",color="#31566d",lw=1.3,shrinkA=0,shrinkB=0))
box(.5,.92,.86,.115,"Tune six modes on 100 queries\nFive rounds, shuffled order")
box(.5,.73,.86,.115,"Keep modes with ≥95% mean recall\nChoose the lowest mean latency")
link(.5,.854,.5,.80)
box(.5,.56,.67,.084,"Lock the choice before testing",True)
link(.5,.663,.5,.615)
box(.25,.345,.45,.145,"Evaluate 100 new queries\nOne and four clients")
box(.75,.345,.45,.145,"Check three rebuilds\nand handwritten digits")
for x in [.25,.75]:
    link(.5,.51,x,.428)
    link(x,.265,.5,.191)
box(.5,.105,.92,.14,"Report recall, latency and resource cost\nAudit stability on tuning rounds only")
fig.savefig(out/"fig1b.png",dpi=360);plt.close(fig)
print("Saved report_plots/fig10.png and report_plots/fig1b.png")
