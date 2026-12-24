"""Check the original ANN-Benchmarks exact baseline and run an image workload."""
import os,sys,subprocess,time,json,csv,random
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from qdrant_client import QdrantClient,models
import sensitivity as study
from sensitivity import out,stamp,url
ann=Path(os.getenv("ANN_SOURCE","../ann"))
sha=subprocess.check_output(["git","-C",str(ann),"rev-parse","HEAD"],text=True).strip()
assert sha=="2e081ad32c1eccab72dcb739ad886c310b90f715"
sys.path.insert(0,str(ann.resolve()))
from ann_benchmarks.algorithms.bruteforce.module import BruteForceBLAS
print(stamp(),"python -u transfer.py")
print("ANN-Benchmarks",sha,"BruteForceBLAS angular")
def baseline(label,x,queries,truth):
    base=BruteForceBLAS("angular")
    base.fit(x.copy())
    for v in queries[:10]:base.query(v,10)
    rows=[]
    for trial in range(1,6):
        for i,v in enumerate(queries):
            start=time.perf_counter()
            ids=base.query(v,10)
            ms=1000*(time.perf_counter()-start)
            rows.append([trial,i,ms,len(set(ids)&set(truth[i]))," ".join(map(str,ids))])
    df=pd.DataFrame(rows,columns=["trial","query","ms","hits","ids"])
    df.to_csv(out/(label+"_blas.csv"),index=False)
    print(label,"BLAS mean ms %.4f, ID agreement %.3f%%"%(df.ms.mean(),10*df.hits.mean()))
baseline("test",study.x,np.load(out/"test_queries.npy"),np.loadtxt(out/"test_truth.csv",delimiter=",",dtype=int))
X=load_digits().data.astype("float32")
X/=np.linalg.norm(X,axis=1,keepdims=True)
perm=np.random.default_rng(2104).permutation(len(X))
x=X[perm[100:]]
study.queries=X[perm[:100]]
study.ref=np.argsort(-(study.queries@x.T),axis=1,kind="stable")[:,:10]
np.savetxt(out/"digits_truth.csv",study.ref,delimiter=",",fmt="%d")
baseline("digits",x,study.queries,study.ref)
selected=json.loads((out/"selection.json").read_text())["selected"]
study.collection="seg2102_digits_"+str(time.time_ns())
study.phase="digits"
print(stamp(),"digits",study.collection,x.shape,study.queries.shape,"selected",selected)
with ExitStack() as stack:
    c=QdrantClient(url=url,timeout=60)
    stack.callback(c.close)
    c.create_collection(collection_name=study.collection,vectors_config=models.VectorParams(size=64,distance=models.Distance.COSINE),hnsw_config=models.HnswConfigDiff(m=16,ef_construct=100,full_scan_threshold=10),optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10))
    c.upsert(collection_name=study.collection,points=models.Batch(ids=list(range(len(x))),vectors=x.tolist()),wait=True)
    for _ in range(120):
        info=c.get_collection(study.collection)
        if info.indexed_vectors_count==len(x) and str(info.status)=="green":break
        time.sleep(1)
    else:raise RuntimeError(str(info))
    print(info.status,"indexed",info.indexed_vectors_count)
    (out/"digits_collection.json").write_text(info.model_dump_json(indent=2))
    study.clients=[c];study.pool=stack.enter_context(ThreadPoolExecutor(max_workers=1))
    study.f=stack.enter_context((out/"digits_requests.csv").open("x",newline=""))
    study.raw=csv.writer(study.f)
    study.raw.writerow(["phase","clients","trial","mode","query","ms","hits","ids"])
    trials=[]
    for r in range(1,6):
        order=list(dict.fromkeys(["exact","40",selected]))
        random.Random(2104+r).shuffle(order)
        for mode in order:trials.append(study.block(mode,1,r))
        print(stamp(),"round",r,order)
    df=pd.DataFrame(trials)
    df.to_csv(out/"digits_trials.csv",index=False)
    print(df.groupby("mode")[["mean_ms","p95_ms","recall","qps"]].mean().round(4).to_string())
    print(stamp(),"Digits complete")
