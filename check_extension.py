"""Validate the saved records without querying any database."""
import pandas as pd,numpy as np,json,os
from pathlib import Path
out=Path(os.getenv("STUDY_OUT","extension"))
def read(file):return pd.read_csv(out/(file+".csv"),dtype={"mode":str})
def validate(a):
    for row in a.itertuples():
        ids=set(map(int,row.ids.split()))
        assert len(ids)==10 and len(ids&set(ref[row.query]))==row.hits
combined=[]
for prefix in ["","digits_","rebuild_"]:
    data=read(prefix+"requests");trials=read(prefix+"trials")
    for phase,sub in data.groupby("phase"):
        ref=np.loadtxt(out/(("test" if phase=="rebuild" else phase)+"_truth.csv"),delimiter=",",dtype=int)
        validate(sub)
        if phase in ("test","digits"):
            b=read(phase+"_blas")
            assert len(b)==500 and b.hits.eq(10).all()
            validate(b)
        print(phase,len(sub),"requests checked against exact IDs")
    for z in trials.itertuples():
        a=data[(data.phase==z.phase)&(data.trial==z.trial)&(data["mode"]==z.mode)]
        assert sorted(a["query"])==list(range(100))
        np.testing.assert_allclose([a.ms.mean(),a.ms.quantile(.95),a.hits.mean()/10],[z.mean_ms,z.p95_ms,z.recall])
    assert len(trials)*100==len(data)
    combined.append(trials)
df=pd.concat(combined)
modes=len({"40","exact",json.loads((out/"selection.json").read_text())["selected"]})
assert df.groupby("phase").size().to_dict()==dict(tune=30,test=30,load=5*modes,digits=5*modes,rebuild=3*modes)
s=df.groupby(["phase","mode"])[["mean_ms","p95_ms","recall","qps","cpu_s","end_MiB"]].agg(["mean","std"])
s.columns=["_".join(col) for col in s.columns]
s.to_csv(out/"summary.csv")
t=s.loc["tune"]
winner=t.loc[t.recall_mean>=.95,"mean_ms_mean"].idxmin()
assert winner==json.loads((out/"selection.json").read_text())["selected"]
print("Verified tuning selection:",winner)
print(s.loc["test"][["mean_ms_mean","mean_ms_std","p95_ms_mean","recall_mean","qps_mean"]].round(4).to_string())
print("PASS:",len(df),"blocks,",100*len(df),"Qdrant requests and 1000 ANN-Benchmarks reference queries")

