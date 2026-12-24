"""Three fresh Qdrant indexes. One block per mode on each build."""
import time,json,csv,random
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from qdrant_client import QdrantClient,models
import sensitivity as s
out=s.out
selected=json.loads((out/"selection.json").read_text())["selected"]
s.phase="rebuild"
s.queries=np.load(out/"test_queries.npy")
s.ref=np.loadtxt(out/"test_truth.csv",delimiter=",",dtype=int)
print(s.stamp(),"python -u rebuild.py | three new indexes | fixed test split")
with ExitStack() as stack:
    c=QdrantClient(url=s.url,timeout=90)
    stack.callback(c.close)
    s.clients=[c];s.pool=stack.enter_context(ThreadPoolExecutor(max_workers=1))
    s.f=stack.enter_context((out/"rebuild_requests.csv").open("x",newline=""))
    s.raw=csv.writer(s.f)
    s.raw.writerow(["phase","clients","trial","mode","query","ms","hits","ids"])
    rows=[]
    for r in range(1,4):
        s.collection="seg2102_build_"+str(time.time_ns())
        c.create_collection(collection_name=s.collection,vectors_config=models.VectorParams(size=128,distance=models.Distance.COSINE),hnsw_config=models.HnswConfigDiff(m=16,ef_construct=100,full_scan_threshold=10),optimizers_config=models.OptimizersConfigDiff(indexing_threshold=100))
        ids=np.random.default_rng(3100+r).permutation(len(s.x))
        for i in range(0,len(ids),500):
            batch=ids[i:i+500]
            c.upsert(collection_name=s.collection,points=models.Batch(ids=batch.tolist(),vectors=s.x[batch].tolist()),wait=True)
        for _ in range(150):
            info=c.get_collection(s.collection)
            if info.indexed_vectors_count==len(ids) and str(info.status)=="green":break
            time.sleep(1)
        else:raise RuntimeError("Index incomplete")
        print(s.stamp(),s.collection,info.indexed_vectors_count,"indexed, seed",3100+r)
        order=list(dict.fromkeys(["exact","40",selected]))
        random.Random(3100+r).shuffle(order)
        for mode in order:
            row=s.block(mode,1,r)
            rows.append(row)
            print("build %d mode %5s mean %7.3f ms P95 %7.3f ms recall %.1f%%"%(r,mode,row["mean_ms"],row["p95_ms"],100*row["recall"]))
        pd.DataFrame(rows).to_csv(out/"rebuild_trials.csv",index=False)
    print(s.stamp(),"Rebuild check complete")
