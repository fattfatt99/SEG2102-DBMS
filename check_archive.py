from pathlib import Path
import pandas as pd, numpy as np
import subprocess,sys,tempfile
root=Path.cwd()
r=Path("results_repeated")
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable,str(root/"generate_dataset.py")],cwd=tmp,check=True)
    for f in (Path(tmp)/"data").glob("*.npy"):
        np.testing.assert_allclose(np.load(f),np.load(root/"data"/f.name),atol=1e-7,rtol=1e-6)
print("Seed 42 inputs match within float32 tolerance.")
df=pd.read_csv(r/"all_trials.csv")
keys=["database","dataset_size","trial"]
def ordered(x): return x.sort_values(keys).reset_index(drop=True)
parts=[pd.read_csv(p).assign(trial=int(p.stem[-1])) for p in r.glob("*_trial_*.csv")]
if len(parts)!=15 or len(df)!=45 or df.duplicated(keys).any(): raise ValueError("Check trial coverage")
raw=pd.concat(parts)
pd.testing.assert_frame_equal(ordered(raw),ordered(df[raw.columns]),check_dtype=False)
metrics=["insertion_seconds","avg_search_ms","p95_search_ms"]
s=df.groupby(keys[:2])[metrics].agg(["mean","std"])
s.columns=["_".join(c) for c in s.columns]
pd.testing.assert_frame_equal(s,pd.read_csv(r/"summary_statistics.csv").set_index(keys[:2]).sort_index())
print("45 rows match 15 trial files. All nine group summaries agree.")
print(s.round(4).to_string())
q=pd.read_csv("results/qdrant_indexed_results.csv")
print("Supplementary Qdrant")
print(q[metrics[1:]].agg(["mean","std"]).round(4))
for name in ["recall_results","qdrant_indexed_recall"]:
    print("Recorded only:",pd.read_csv("results/"+name+".csv").to_string(index=False))
print("Offline consistency check only. No database queries executed.")
