"""Display the measured results and verify the diagnostic and index counts."""
import pandas as pd
from pathlib import Path
read = pd.read_csv
s=read('results_repeated/summary_statistics.csv')
r=read('results/recall_results.csv').set_index('database').recall_at_10
q=read('results/qdrant_indexed_results.csv')
qr=read('results/qdrant_indexed_recall.csv').iloc[0].recall_at_10
d=read('results/qdrant_connection_diagnostic.csv')
assert len(s)==9 and len(q)==5 and len(d)==10
assert set(d.address)=={'localhost','127.0.0.1'}
assert d.returned_points.eq(10).all() and d.groupby('query_number').address.nunique().eq(2).sum()==5
print('Five trials per row | sample SD | P95 averaged over trial P95s')
print(f'{"Configuration":22} {"N":>6}   {"Insert (s)":18} {"Mean (ms)":18} {"P95 (ms)":18} Recall@10')
def pair(m,sd):
    return f'{m:.4f} +/- {sd:.4f}'
for row in s.itertuples():
    a,b,c=[pair(getattr(row,k+'_mean'),getattr(row,k+'_std')) for k in ('insertion_seconds','avg_search_ms','p95_search_ms')]
    score=f'{r[row.database]:.1%}' if row.dataset_size==10000 else '-'
    print(f'{row.database:22} {row.dataset_size:6}   {a:18} {b:18} {c:18} {score}')
b,c=[pair(q[k].mean(),q[k].std()) for k in ('avg_search_ms','p95_search_ms')]
print(f'{"Qdrant indexed":22} {10000:6}   {"reused collection":18} {b:18} {c:18} {qr:.1%}')
print('\nIndexed Qdrant diagnostic | five matched pairs | mean latency (ms)')
print(d.groupby('address').latency_ms.mean().round(4).to_string())
print('\nRecall was evaluated separately on 100 queries at N = 10,000.')
