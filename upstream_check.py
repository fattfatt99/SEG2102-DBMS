"""Run the ANN-Benchmarks random-xs angular generator and exact baseline."""
import os,sys,subprocess,tempfile,csv,time
from pathlib import Path
import h5py,numpy as np
root=Path(os.environ.get("ANN_SOURCE","../ann"))
sha=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
assert sha=="2e081ad32c1eccab72dcb739ad886c310b90f715"
sys.path.insert(0,str(root.resolve()))
from ann_benchmarks.datasets import DATASETS
from ann_benchmarks.algorithms.bruteforce.module import BruteForceBLAS
from ann_benchmarks.plotting.metrics import get_recall_values,knn_threshold
key="random-xs-20-angular"
print("python -u upstream_check.py | ANN-Benchmarks",sha)
print("Generating",key)
with tempfile.TemporaryDirectory() as tmp:
    path=str(Path(tmp)/"original.hdf5")
    DATASETS[key](path)
    with h5py.File(path,"r") as f:
        x=f["train"][:];q=f["test"][:];expected=f["distances"][:,:10]
        refs=f["neighbors"][:,:10]
    print("Train",x.shape,"Test",q.shape)
    alg=BruteForceBLAS("angular")
    alg.fit(x.copy())
    hits=[];dist=[]
    out=Path(os.environ.get("STUDY_OUT","extension"))
    out.mkdir(exist_ok=True)
    with (out/"upstream.csv").open("w",newline="") as fp:
        w=csv.writer(fp);w.writerow(["query","hits","ms","ids"])
        for i,v in enumerate(q):
            start=time.perf_counter()
            res=list(alg.query_with_distances(v,10))
            ms=(time.perf_counter()-start)*1000
            ids=[k for k,_ in res]
            hits.append(len(set(ids)&set(refs[i])))
            dist.append(sorted(d for _,d in res))
            w.writerow([i,hits[-1],ms," ".join(map(str,ids))])
    print("Official distance-threshold recall",get_recall_values(expected,dist,10,knn_threshold)[0])
    print("Strict ID agreement",sum(hits),"/",len(q)*10)
    print("Ground truth and query code share the upstream exact implementation.")
