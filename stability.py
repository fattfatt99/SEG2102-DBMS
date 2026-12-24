"""Offline diagnostic of selection stability. Never reads test or load metrics for selection."""
from pathlib import Path
from itertools import product
from collections import Counter
from math import isclose
from statistics import mean
import csv,json,hashlib,os

source=Path(os.environ.get("STUDY_OUT","extension"))
dest=source/"stability"
dest.mkdir(exist_ok=True)
modes=["exact","20","40","80","160","320"]
rounds=list(range(1,6))
def read(filename):
    with (source/filename).open(newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["phase"]=="tune"]
def save(name,rows):
    with (dest/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check(ok,detail):
    if not ok: raise ValueError(detail)
truth=[set(map(int,line.split(","))) for line in (source/"tune_truth.csv").read_text().splitlines()]
queries=read("requests.csv")
trials=read("trials.csv")
check(len(queries)==3000 and len(trials)==30 and len(truth)==100,"unexpected sample size")
data={}
for row in trials:
    n=int(row["trial"]); c=row["mode"]
    items=[r for r in queries if r["mode"]==c and int(r["trial"])==n]
    check(sorted(int(r["query"]) for r in items)==list(range(100)),"query coverage")
    for r in items:
        ids=set(map(int,r["ids"].split()))
        check(len(ids)==10 and len(ids&truth[int(r["query"])])==int(r["hits"]),"ID mismatch")
    latency=mean(float(r["ms"]) for r in items)
    hits=sum(int(r["hits"]) for r in items)
    check(isclose(latency,float(row["mean_ms"]),abs_tol=1e-8) and isclose(hits/1000,float(row["recall"])),"summary mismatch")
    data[n,c]=(latency,hits)
check(set(data)==set(product(rounds,modes)),"block coverage")
def rank(sample,threshold=95):
    ranked=[]
    for c in modes:
        ms=mean(data[n,c][0] for n in sample)
        hits=sum(data[n,c][1] for n in sample)
        if hits>=10*threshold*len(sample):
            ranked.append((c,ms,hits/(1000*len(sample))))
    return sorted(ranked,key=lambda z:z[1])
locked=json.loads((source/"selection.json").read_text())
full=rank(rounds)[0][0]
check(locked["min_recall"]==.95 and full==locked["selected"],"locked selection differs")
print("Qdrant | offline analysis of archived tuning measurements")
print("Verified 3,000 timed queries, 30 blocks, 6 modes and 5 paired rounds.")
print("Target: 95% mean Recall@10. Original selection:",full)
print("Omitted    Winner   Mean ms    Recall    Runner-up   Gap ms")
rows=[]
for omit in [0]+rounds:
    sample=[n for n in rounds if n!=omit]
    ranking=rank(sample)
    c,ms,r=ranking[0]
    second,next_ms,_=ranking[1]
    label=str(omit) if omit else "none"
    print(f"{label:8} {c:>8}  {ms:8.4f}   {r:7.1%}    {second:>8}  {next_ms-ms:7.4f}")
    rows.append(dict(omitted=label,winner=c,mean_ms=ms,recall=r,runner_up=second,gap_ms=next_ms-ms,retains_original=c==full))
save("leave_one_out.csv",rows)
print("Original selection retained:",sum(r["retains_original"] for r in rows[1:]),"of 5 omissions")
sweep=[]
for target in [90,95,99]:
    result=rank(rounds,target)
    sweep.append(dict(target=target,eligible=" ".join(v[0] for v in result),winner=result[0][0],mean_ms=result[0][1]))
    print("Threshold",target,"% | eligible",len(result),"| winner",result[0][0])
save("thresholds.csv",sweep)
tally=Counter(rank(sample)[0][0] for sample in product(rounds,repeat=5))
print("Paired resampling: all 3,125 ordered five-round draws with replacement")
freq=[]
for c in modes:
    freq.append(dict(mode=c,wins=tally[c],share=tally[c]/3125))
    print(f"{c:>6}    {tally[c]:4}   {tally[c]/3125:6.2%}")
save("paired_resampling.csv",freq)
(dest/"input_sha256.json").write_text(json.dumps({n:sha(source/n) for n in ["trials.csv","requests.csv","selection.json","tune_truth.csv"]},indent=2))
print("Descriptive sensitivity only. No retuning on held-out data.")
print("Saved CSVs and SHA-256 input hashes in",dest)
