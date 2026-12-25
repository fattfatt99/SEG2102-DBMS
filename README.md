# SEG2102 · Vector search with three Docker databases

This repository contains a fresh Windows run on 25 December 2026 (UTC+08). The benchmark compares Qdrant exact search, MongoDB Atlas Local vector search and PostgreSQL with pgvector. An additional test reuses the final Qdrant collection after enabling indexing. All data are synthetic.

## Reproduce the experiment

Use a clean clone, Windows PowerShell, Docker Desktop with Linux containers and Python 3.14 (tested with 3.14.5). The scripts recreate benchmark tables and collections and overwrite results. Keep the committed evidence in a separate clone. Use dedicated local containers only. The Compose file contains disposable local test credentials. Do not reuse them elsewhere. Ensure ports 6333, 27017 and 5433 are free. Docker image digests are recorded in [docker.txt](evidence/docker.txt). For exact images use the listed name@sha256 values in place of the moving tags.

~~~powershell
git clone https://github.com/fattfatt99/SEG2102-DBMS.git
cd SEG2102-DBMS
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-tested.txt
$env:PGHOSTADDR = "127.0.0.1"
$env:PGCONNECT_TIMEOUT = "8"
$env:PYTHONUNBUFFERED = "1"
$env:MPLBACKEND = "Agg"
docker compose -p seg2102fresh up -d
docker compose -p seg2102fresh ps
~~~

Wait for MongoDB to be healthy. The supplied arrays are ready to use. To regenerate them use the environment's Python with generate_dataset.py. The fixed seed is 42. The smaller inputs are prefixes of the 10,000-vector dataset.

~~~powershell
& $py test_connections.py
& $py run_repeated_benchmarks.py
& $py analyze_repeated_results.py
& $py validate_experiments.py
& $py evaluate_recall.py
& $py verify_postgresql_index.py
~~~

Check the connection messages for success. The PostgreSQL benchmark creates the vector extension on first use. Baseline recall requires the retained 10,000 records, so run it before changing the Qdrant configuration. The PostgreSQL plan check disables sequential scans in its session. It shows an available index path and cannot prove which plan every timed query used.

~~~powershell
& $py enable_qdrant_index.py
& $py check_qdrant_index.py
~~~

Wait until the status is green and the indexed count reaches 10,000. Repeat the check if needed.

~~~powershell
& $py benchmark_qdrant_indexed.py
& $py evaluate_qdrant_indexed_recall.py
& $py diagnose_qdrant.py
& $py check_archive.py
& $py report_plots.py
& $py show_results.py
& $py verify_neighbors.py
docker compose -p seg2102fresh stop
~~~

## Interpreting the measurements

Each baseline rebuilds the data for five trials at 1,000, 5,000 and 10,000 vectors. Each trial warms up with ten queries and times 100 top-ten queries. The 45 rows in [all_trials.csv](results_repeated/all_trials.csv) cover 4,500 timed requests. The supplementary five trials share one indexed collection. The P95 column averages the five within-trial percentiles. Error bars show sample SD across trials. Recall uses the final retained dataset and a separate 100-query evaluation.

The run uses 127.0.0.1 for Qdrant and PostgreSQL and localhost for MongoDB. An earlier attempt stalled connecting to PostgreSQL through localhost. Its partial timings were excluded. PGHOSTADDR fixes the PostgreSQL address for the full rerun. The Qdrant diagnostic alternates the first client across five matched pairs at ef 40 with exact search disabled. It is a small client-side check. Do not generalize it to engine performance or combine it with historical runs. Workload, host activity, index construction and cache state can change results.

## Execution evidence

[![Play the subtitled SEG2102 database demonstration on YouTube](https://markdown-videos-api.jorgenkh.no/youtube/8sgVJZDxRm8?width=1280&height=720)](https://youtu.be/8sgVJZDxRm8)

[Watch the subtitled demonstration on YouTube](https://youtu.be/8sgVJZDxRm8) · [Download the MP4 from GitHub](https://raw.githubusercontent.com/fattfatt99/SEG2102-DBMS/main/evidence/SEG2102-Highlighted.mp4)

### Docker Desktop and Windows PowerShell · 26 December 2026

[Running containers](evidence/native/docker.png) · [Live retrieval](evidence/native/neighbours.png) · [Baseline summary](evidence/native/summary.png) · [Validation](evidence/native/validation.png) · [Selection stability](evidence/native/stability.png) · [Paired latency](evidence/native/paired.png) · [Plot generation](evidence/native/plots.png)

These screenshots come from a separate working copy of commit `418abe4e`. With the three original containers running, `python -u verify_neighbors.py` queried the retained collections using 100 queries. Exact Qdrant matched 1,000 of 1,000 reference neighbours, indexed Qdrant matched 929, pgvector matched 525 and MongoDB matched 942. MongoDB recall in this check was 94.2%, compared with 94.8% in the primary evaluation and 94.4% in the first follow-up. The cause of the variation is unknown. The original report measurements and first follow-up file remain unchanged.

The remaining PowerShell screenshots show scripts running on saved measurements. No new benchmark timings were collected. The final command regenerates [Recall@10](report_plots/fig6.png) and [mean latency](report_plots/fig7.png) alongside Figures 8 and 9.

### Original execution evidence

The JPGs are Windows screenshots of a Python monitor. **Execution log** views display output captured from the named command. **Live execution** views run the listed commands as subprocesses and display their output. **Generated graphs** shows the four PNGs from report_plots. Full log files preserve the lines outside the visible window.

| Stage | Screenshot | Supporting data |
|---|---|---|
| Baseline trials | [Qdrant](evidence/qdrant.jpg) · [MongoDB](evidence/mongodb.jpg) · [PostgreSQL](evidence/postgresql.jpg) · [Completion](evidence/completion.jpg) | [Timestamped output](evidence/run_repeated_benchmarks.txt) · [Individual trials](results_repeated/) |
| Validation | [Checks](evidence/validation.jpg) | [Summary](results_repeated/summary_statistics.csv) · [Recalculation](evidence/check_archive.txt) |
| Baseline recall | [Recall@10](evidence/recall.jpg) | [CSV](results/recall_results.csv) · [PostgreSQL plan](evidence/verify_postgresql_index.txt) |
| Indexed search | [Latency](evidence/indexed.jpg) · [Recall](evidence/indexed-recall.jpg) | [Index configuration](evidence/check_qdrant_index.txt) · [Timing](results/qdrant_indexed_results.csv) · [Recall](results/qdrant_indexed_recall.csv) |
| Connection test | [Paired observations](evidence/diagnostic.jpg) | [Raw measurements](results/qdrant_connection_diagnostic.csv) |
| Follow-up | [Docker and live neighbour check](evidence/live.jpg) | [Returned IDs and exact reference sets](results/followup_neighbors.jsonl) |
| Analysis | [Summary](evidence/summary.jpg) · [Graphs](evidence/graphs.jpg) | [Full-size report plots](report_plots/) · [Original analysis plots](charts_final/) |

The follow-up reads all three databases again after Qdrant indexing. Its exact Qdrant queries explicitly request exact search. Its IDs document that separate verification pass. Timing scripts save trial aggregates. They do not retain every individual latency.

## Results at 10,000 vectors

| Configuration | Mean latency (ms) | Mean trial P95 (ms) | Recall@10 |
|---|---:|---:|---:|
| MongoDB | 9.4481 ± 1.0327 | 11.5652 ± 1.2442 | 94.8% |
| PostgreSQL pgvector | 2.7744 ± 0.6729 | 3.9293 ± 0.8768 | 52.5% |
| Qdrant exact | 12.8714 ± 3.3811 | 29.8239 ± 6.9572 | 100.0% |
| Qdrant indexed | 9.5371 ± 0.6640 | 25.2515 ± 2.2682 | 92.9% |

Across five paired queries the indexed Qdrant client averaged 2033.69 ms via localhost and 11.36 ms via 127.0.0.1. The ratio of these means was 178.97×.

**Follow-up check.** MongoDB returned 944 of 1,000 reference neighbours (94.4%) in the later ID-level check, versus 94.8% in the primary evaluation. The recorded difference is 0.4 percentage points. Its cause was not isolated. The other three follow-up scores matched the primary measurements. The table uses the primary evaluation throughout. The follow-up file cannot reconstruct the primary retrieval IDs.

## Additional experiment · selecting a Qdrant search setting

The primary comparison above remains unchanged. This second experiment uses the retained index and two **new** query sets. The rule selects the lowest mean latency among exact search and ef values 20, 40, 80, 160 and 320 whose tuning Recall@10 is at least 95%. It locks the choice before generating test queries. Ties follow the order listed in the script. The target applies to the aggregate, not every query.

| Test on 100 held-out queries | Mean ms | P95 ms | Recall@10 | Queries/s |
|---|---:|---:|---:|---:|
| Fixed ef 40 | 11.061 | 24.170 | 93.6% | 90.22 |
| Selected ef 320 | 12.780 | 25.978 | 100% | 78.11 |
| Exact | 12.364 | 25.732 | 100% | 82.67 |
| Selected ef 320, four clients | 10.785 | 27.458 | 100% | 328.41 |

The selected mode met the target. It took 15.5% longer than ef 40 at one client. The fastest eligible setting in hindsight was ef 80 (99.3%, 11.641 ms). The selection stayed locked. Exact and ef 320 matched on recall. Their small timing difference should not be interpreted as statistically significant.

### Running the extension

Use a fresh clone. Run the primary pipeline through the indexed stage first. Start the retained Qdrant service if stopped. Keep the same Compose project name for container counters. The following PowerShell commands assume the virtual environment defined above and Git. The original ANN-Benchmarks project is cloned beside this repository. If the directory already exists, use a separate fresh directory and set ANN_SOURCE to its path.

~~~powershell
docker compose -p seg2102fresh up -d qdrant
& $py check_qdrant_index.py
git clone https://github.com/erikbern/ann-benchmarks.git ../ann
git -C ../ann checkout 2e081ad32c1eccab72dcb739ad886c310b90f715
$env:STUDY_OUT = "extension-rerun"
& $py -u sensitivity.py
& $py -m pip install -r requirements-extension.txt
$env:OPENBLAS_NUM_THREADS = "1"
& $py -u transfer.py
& $py -u upstream_check.py
Remove-Item Env:OPENBLAS_NUM_THREADS
& $py -u rebuild.py
& $py check_extension.py
& $py extension_plots.py
docker compose -p seg2102fresh stop qdrant
~~~

Wait for 10,000 indexed points before starting. The scripts refuse to overwrite request logs. For another pass choose a new STUDY_OUT. Plotting writes to report_plots in the clone. The image and rebuild runs create four uniquely named collections, leaving the primary collection intact. Timing and the selected mode can change. The archived run used a local package directory for the extra ANN dependencies, and one OpenBLAS thread for transfer and upstream_check.

### Evidence and interpretation

- [Tuning](evidence/tuning.jpg), [held-out test](evidence/holdout.jpg), [four clients](evidence/concurrency.jpg) and [timestamped log](evidence/sensitivity.txt). Five shuffled rounds per setting per phase. Unit-normalised Gaussian vectors use seeds 2102 and 2103. Each client warms up with its first ten assigned requests, then times its share of 100 queries. Four persistent clients handle 25 queries each after a barrier. Throughput divides 100 by the interval from first start to last finish. The client-count phases were sequential.
- [Image transfer and BLAS](evidence/transfer.jpg) and [log](evidence/transfer.txt). A seeded permutation (2104) of [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) provides 100 queries and 1,697 indexed 64-dimensional pixel vectors. Exact, ef 40 and ef 320 all achieved 100% neighbour recall. This is not classification accuracy. No digit images are redistributed.
- [Fresh indexes](evidence/rebuild.jpg) and [log](evidence/rebuild.txt). Three new collections use shuffled insertion seeds 3101 through 3103. Each build gets one test block per setting. Rebuild timings include different background conditions and should be compared within this phase.
- [Upstream check](evidence/upstream.jpg) and [log](evidence/upstream.txt). The unchanged [ANN-Benchmarks source](https://github.com/erikbern/ann-benchmarks/tree/2e081ad32c1eccab72dcb739ad886c310b90f715) is MIT licensed. See the [license](https://github.com/erikbern/ann-benchmarks/blob/2e081ad32c1eccab72dcb739ad886c310b90f715/LICENSE) and [Aumüller et al.](https://doi.org/10.1016/j.is.2019.02.006). We ran the random-xs-20-angular generator and BruteForceBLAS on its 1,000 queries. This checks one baseline, not the entire paper. The generator and search share the same implementation. Our transfer script independently checks the exact ID sets against NumPy sorting on the project inputs. In-process BLAS time excludes the database client path.
- [Validation screenshot](evidence/extension-check.jpg), [validation output](evidence/extension_check.txt), [graphs](evidence/extension-graphs.jpg), [PNGs](report_plots/), [raw records](extension/) and [summary](extension/summary.csv). Execution-log screenshots show saved command output. The validation window executes a new check. The summary reports mean and sample SD across blocks. Query IDs start at zero. The three rebuilds use test_truth.csv. CPU seconds cover the whole cgroup interval including warm-up and polling overhead. End memory is a cgroup snapshot including cache, not a peak or index size. No isolation from host activity was assumed.

## Selection stability · offline reanalysis

This analysis uses the archived tuning records from commit 8945371. It needs no Docker service or new database calls. Run from the repository root with the tested dependencies. In a new PowerShell session leave STUDY_OUT unset to use the archived extension directory. The two scripts refresh the derived stability files and figures only.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -u stability.py
& $py stability_plots.py
~~~

The [analysis code](stability.py) verifies the 3,000 tuning requests against the saved reference IDs, checks the 30 block summaries and reproduces the locked choice. Within each retained sample, it computes mean Recall@10 and mean client latency across rounds. It keeps the eligible mode with the lowest latency, breaking ties in the order exact, 20, 40, 80, 160, 320. All six modes from a round move together. The test set never enters selection.

| Omitted tuning round | Selected | Mean ms | Runner-up | Gap ms |
|---|---|---:|---|---:|
| None | ef 320 | 11.4983 | ef 80 | 0.1731 |
| 1 | ef 80 | 11.1447 | ef 320 | 0.1538 |
| 2 | ef 320 | 11.4470 | ef 40 | 0.4589 |
| 3 | Exact | 11.3663 | ef 160 | 0.1174 |
| 4 | ef 320 | 11.2696 | ef 80 | 0.2531 |
| 5 | ef 320 | 11.4200 | Exact | 0.3474 |

With all rounds retained, thresholds of 90%, 95% and 99% selected ef 320. Only 95% was the original target. Omitting one round retained ef 320 in three of five cases. Exhaustively enumerating all 5^5 ordered resamples with replacement selected ef 320 in 1,277 of 3,125 draws (40.86%). This is a descriptive frequency conditional on five rounds, not a probability of future success or an independent validation sample. Repeated tuning queries do not represent new users or new workloads.

[Live execution screenshot](evidence/stability-run.jpg) · [Graph screenshot](evidence/stability-graphs.jpg) · [Console output](evidence/stability.txt) · [Workflow](report_plots/fig1b.png) · [Selection frequencies](report_plots/fig10.png) · [Plot code](stability_plots.py)

[Omissions](extension/stability/leave_one_out.csv) · [Thresholds](extension/stability/thresholds.csv) · [Resampling counts](extension/stability/paired_resampling.csv) · [Input file hashes](extension/stability/input_sha256.json). Hashes reflect file bytes and can change if Git converts line endings.

## Paired latency comparison for Fig. 7

From the repository root run `python -u paired_latency.py` with Python 3.12 or later. This offline check uses the standard library and [archived trials](extension/trials.csv). It overwrites only the two paired CSVs. It does not start Docker or retune the index.

Within each phase and round, subtract the single-client mean latency at ef 320 from that at ef 80. Positive differences favour ef 320. The SD is the sample standard deviation of the five paired differences. Win counts compare these two settings only.

| Phase | Mean difference (ms) | Sample SD (ms) | ef 80 wins | ef 320 wins |
| --- | ---: | ---: | ---: | ---: |
| Tuning | +0.173 | 2.101 | 3 | 2 |
| Held-out test | −1.139 | 1.223 | 4 | 1 |

During tuning the two wins for ef 320 totalled 4.516 ms across round means, exceeding the 3.651 ms from the three wins for ef 80. Selection used mean latency among eligible configurations.

[Script](paired_latency.py) · [Round results](extension/paired_rounds.csv) · [Summary](extension/paired_summary.csv) · [Console output](evidence/paired_latency.txt) · [Live execution screenshot](evidence/paired_latency.jpg)
