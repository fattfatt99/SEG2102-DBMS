"""Qdrant extension. Run in a fresh output directory after the indexed experiment."""
import csv, json, os, random, subprocess, time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import numpy as np
import pandas as pd
from qdrant_client import QdrantClient,models
from contextlib import ExitStack
out=Path(os.getenv("STUDY_OUT","extension"))
out.mkdir(exist_ok=True)
collection="benchmark_qdrant"
url="http://127.0.0.1:6333"
x=np.load("data/vectors_10000.npy")
modes=["exact","20","40","80","160","320"]
def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")
def usage():
    raw=subprocess.check_output(["docker","compose","-p","seg2102fresh","exec","-T","qdrant","cat","/sys/fs/cgroup/memory.current","/sys/fs/cgroup/cpu.stat"],text=True).splitlines()
    return int(raw[0]),int(next(v.split()[1] for v in raw if v.startswith("usage_usec ")))
def request(c,v,mode):
    return c.query_points(collection_name=collection,query=v.tolist(),limit=10,search_params=models.SearchParams(exact=True) if mode=="exact" else models.SearchParams(exact=False,hnsw_ef=int(mode))).points
def worker(c,ids,mode,gate):
    for i in ids[:10]:request(c,queries[i],mode)
    gate.wait(timeout=60)
    start=time.perf_counter()
    rows=[]
    for i in ids:
        t=time.perf_counter()
        points=request(c,queries[i],mode)
        ms=(time.perf_counter()-t)*1000
        found=[int(z.id) for z in points]
        assert len(set(found))==10
        rows.append((i,round(ms,6),len(set(found)&set(ref[i]))," ".join(map(str,found))))
    return start,time.perf_counter(),rows
def block(mode,n,r):
    before,cpu=usage()
    gate=Barrier(n)
    jobs=[pool.submit(worker,clients[j],range(j,100,n),mode,gate) for j in range(n)]
    runs=[job.result() for job in jobs]
    after,endcpu=usage()
    duration=max(b for a,b,c in runs)-min(a for a,b,c in runs)
    rows=sorted(row for _,_,batch in runs for row in batch)
    assert len(rows)==100
    for row in rows:raw.writerow([phase,n,r,mode,*row])
    f.flush()
    ms=[v[1] for v in rows]
    hits=sum(v[2] for v in rows)
    if mode=="exact":assert hits==1000
    return dict(phase=phase,clients=n,trial=r,mode=mode,mean_ms=np.mean(ms),p95_ms=np.percentile(ms,95),recall=hits/1000,qps=100/duration,cpu_s=(endcpu-cpu)/1e6,end_MiB=after/2**20,start_MiB=before/2**20)
if __name__=="__main__":
    print(stamp(),"python -u sensitivity.py | minimum tuning Recall@10 = 0.95")
    trials=[]
    with ExitStack() as stack:
        clients=[QdrantClient(url=url,timeout=30) for _ in range(4)]
        for c in clients:stack.callback(c.close)
        info=clients[0].get_collection(collection)
        print("Qdrant",clients[0].info().version,info.status,info.points_count,"points",info.indexed_vectors_count,"indexed")
        assert info.points_count==info.indexed_vectors_count==10000 and str(info.status)=="green"
        (out/"collection.json").write_text(info.model_dump_json(indent=2))
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=4))
        f=stack.enter_context((out/"requests.csv").open("x",newline=""))
        raw=csv.writer(f);raw.writerow(["phase","clients","trial","mode","query","ms","hits","ids"])
        for phase,n,seed in [("tune",1,2102),("test",1,2103),("load",4,2103)]:
            queries=np.random.default_rng(seed).normal(size=(100,128)).astype("float32")
            queries/=np.linalg.norm(queries,axis=1,keepdims=True)
            ref=np.argsort(-(queries@x.T),axis=1,kind="stable")[:,:10]
            np.save(out/(phase+"_queries.npy"),queries)
            np.savetxt(out/(phase+"_truth.csv"),ref,fmt="%d",delimiter=",")
            configs=modes if n==1 else list(dict.fromkeys(["exact","40",selected]))
            print(stamp(),phase,n,"client(s), query seed",seed)
            for r in range(1,6):
                order=list(configs);random.Random(100*n+seed+r).shuffle(order)
                for mode in order:
                    trials.append(block(mode,n,r))
                    pd.DataFrame(trials).to_csv(out/"trials.csv",index=False)
                print(stamp(),"round",r,"order",", ".join(order))
            df=pd.DataFrame(trials)
            g=df[df.phase==phase].groupby("mode",sort=False)[["mean_ms","p95_ms","recall","qps","cpu_s","end_MiB"]].mean().loc[configs]
            print(g.round(4).to_string())
            if phase=="tune":
                selected=g.loc[g.recall>=.95,"mean_ms"].idxmin()
                (out/"selection.json").write_text(json.dumps(dict(min_recall=.95,selected=selected,locked=stamp())))
                print("Locked selection:",selected)
            else:print("Selected mode",selected,"target met:",bool(g.loc[selected,"recall"]>=.95))
    print(stamp(),"Finished",len(trials),"blocks,",len(trials)*100,"measured queries")
