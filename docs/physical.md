# Physical interference pipeline

## Run locally

Use Python 3.11 or 3.12 on Linux or macOS with the repository backend dependencies. LightGBM requires a working OpenMP runtime. Keep the existing Alioth graph module at `src/prism_ml/alioth_artifacts/prism_graph_model.py`. No DB, AWS, cluster, UI or external tracking service is needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make pipeline
make inference
```

The first invocation needs HTTPS access to raw.githubusercontent.com. A trusted offline copy may be placed at `.prism/real/<SHA256>.json`. The same checksum check applies. Use `PYTHON=/path/to/python make pipeline` to select an interpreter and `PRISM_PHYSICAL_ROOT` to isolate a registry. Run from the repository root.

| Command | Effect |
| --- | --- |
| `make dataset` | Verify raw bytes, reconstruct splits and record their hashes and distributions |
| `make train` | Tune all families or load the matching manifest. No test scoring or publication |
| `make evaluate` | Require the matching manifest, compare validation scores and report held-out results without publishing |
| `make pipeline` | Run simulator stress check, dataset, training, evaluation, staged inference, tests and atomic approval |
| `make inference` | Rank two validation candidates with the current approval |
| `make inference INPUT=nodes.json` | Rank a supplied list matching the generated example |
| `PRISM_REFRESH_DAYS=30 make pipeline-watch POLL_SECONDS=86400` | Check daily while running. Retrain once per 30-day UTC epoch bucket, and on version changes |

The default refresh interval is zero, so unchanged inputs reuse the manifest. A changed reviewed source pin, processed CSV, model grid, pipeline or graph code, library version or refresh bucket generates a new model directory. The watcher runs in the foreground. No daemon or scheduled cloud job is installed. New releases require source review and updating the revision, checksum, expected size, schema and test counts. Arbitrary incoming files are ineligible.

## Docker and API

```sh
export PRISM_UID=$(id -u) PRISM_GID=$(id -g)
make pipeline-docker
docker compose -f docker-compose.yml -f compose.physical.yml up -d --build api
```

The overlay mounts `.prism-docker` read-only into the API. Keep the same UID and GID because artifacts have private permissions. Use the same image for training and serving. The API route `POST /api/v1/physical/rank` requires a researcher bearer token. The JSON body is an array like `.prism-docker/models/<version>/example.json`. Each entry has a unique node name, boolean eligibility, and features gpu, victim, solo, neighbor and neighbor_solo. The caller decides capacity eligibility. Only known profiles on one GPU type with a common victim and exact solo throughputs can be compared. A failed load, incompatible input or invalid prediction returns the first eligible node in caller order with fallback set. No eligible node yields null. Duplicate names and invalid request structure are rejected.

The API reads the current approval on each request. Its contract, runtime, code and artifact checks protect against mismatches and accidental corruption. Keep registry writes restricted to trusted operators. Joblib can execute code and the manifest is not a signature. The full rank call includes loading and validation. The evaluation warm timing only includes prediction after loading.

## Evidence and boundaries

* [Stanford Gavel](https://github.com/stanford-futuredata/gavel/tree/c4fa40097339e9608ab71fd64c8bdea96a5e4a4c), Narayanan et al., [OSDI 2020](https://arxiv.org/abs/2008.09213), [MIT](https://github.com/stanford-futuredata/gavel/blob/c4fa40097339e9608ab71fd64c8bdea96a5e4a4c/LICENSE). The [profiler](https://github.com/stanford-futuredata/gavel/blob/c4fa40097339e9608ab71fd64c8bdea96a5e4a4c/scheduler/scripts/profiling/measure_throughput.py) records isolated and packed training job throughputs. The pipeline accepts only scheduler/physical_cluster_throughputs.json, 1,240,159 bytes, SHA-256 `4b5acfe389951edf734df26caf5bbaacbbba2df60e340758c4ed220cd65f963c`. These are published physical benchmark aggregates. Individual raw repetitions and any upstream clipping cannot be independently verified. Some packed values equal the solo value exactly. Exclude simulation_throughputs, unconsolidated variants and multi-GPU jobs.
* [Alioth](https://github.com/StHowling/Alioth), Shi et al., [IPDPS 2023](https://arxiv.org/abs/2307.08949), authors' repository revision 1d31571b9301921aaa29cef89a5a821118710668, MIT repository license. Lab applications were subjected to controlled stress. The [linked archive](https://github.com/StHowling/Alioth/blob/main/data/ReadMe.md) returned HTTP 403 during this audit. The supplied prism_alioth_improved.csv has 1,092 rows with source mul, 23 fields, no nulls, and SHA-256 `f3e2efb7e5eee1b59e3d026894e37b50a571938a2b10049759a0e0d924190ab0`. No reproducible raw-to-aggregate lineage or separate archive license was established. Its checkpoints, split indices, results and frontend predictions are excluded. The graph class is reused as code only.
* SDCBench ZIP and external scenario CSVs remain separate replay inputs. Scalar mode summaries lack the Gavel workload features and the full P99 fingerprints. [Alibaba production traces](https://github.com/alibaba/clusterdata) provide cluster usage context, with no verified mapping to these matched solo and packed profiles. No independent benchmark was pooled or scored.
* Simcluster generates 21 seeded stress observations under simulation/ for probe-mem at load 0.6 on m5.large. Replay-enabled environments skip this check. No simulator row can enter the physical loader. The original API and worker require newly built Kubernetes datasets for P99 training. Existing simulator-based training demos now receive HTTP 422. The legacy pytest integration fixture explicitly mocks backend eligibility within its isolated DB and mocked S3 for its simulated worker tests. It cannot publish into the physical registry. The worker now rejects mixed collection backends and uses matching fingerprints. The automated physical pipeline never calls that training path.

## Model and decision protocol

For each directed victim and neighbor at scale one on K80, P100 or V100, use the two isolated throughputs and three categorical IDs. The target is isolated victim throughput divided by its packed throughput. Require reciprocal arrays, finite nonnegative rates and unique feature records. Discard zero-rate cases, including possible infeasible placements. This biases evaluation toward runnable pairs. No imputation. Split by SHA-256 of sorted job names including batch size modulo ten, with buckets 0–5 for training, 6–7 for validation and 8–9 for test. Reciprocal outcomes and GPU variants stay together. Solo profiles and known jobs are deliberately shared. This tests unseen pairings, not unseen applications or hardware.

Fit one-hot encoding and scaling on training alone. Fit log slowdown with the Alioth model designs adapted to this feature space. A uses interaction Ridge with penalties 1 or 10. B uses LightGBM quantiles .5, .9 and .95 with 7 or 15 leaves, scoring the median. C reuses PrismGraphModel with one neighbor and widths 32 or 64. D uses a Matérn Gaussian process with noise .01 or .1. No fabricated PSI, sensitivity, latency or other Kubernetes inputs. The eight-parameter CPU pressure model and the live P99 bundles cannot be fitted from these profiles.

Minimize validation MAE + 0.2 × (worst GPU MAE + 95th percentile absolute error) + mean replay regret. Each replay compares at least two observed neighbor choices for a fixed GPU and victim. Regret is selected slowdown minus best observed slowdown. Uniform is the expected slowdown of choosing uniformly within each group. Each group has equal weight. Require lower validation MAE than the training median predictor, lower selected slowdown than uniform, median warm inference below 50 ms and compressed size below 64 MB. These are local screening defaults. Freeze selection before test scoring. Regression metrics apply. No classification threshold, calibrated uncertainty, repeated-seed stability study or live scheduling benefit is implied.

The [container report](physical-run.json) records all four fits. The test mean slowdown was 5.32 versus 3.73 for training. Across 66 held-out comparisons C chose 2.714 on average versus 4.567 uniform. The host run selected the same family with different weights and MAE. Compare runs within one runtime. Reports include process CPU time and peak RSS, excluding test subprocesses. The model directories hold the manifest, fitted preprocessors and checkpoints. The approved.json pointer changes only after staged ranking and tests pass. Keep old versions for rollback by atomically restoring a compatible trusted approval.

The live runner divides colocated P99 by median solo P99 for the same target, node and load. The Kubernetes extender uses calibrated upper bounds with neutral fallback. Neither is changed. Live promotion needs independently collected compatible fingerprints, pre-placement signals, solo and colocated P99 measurements, and a controlled placement evaluation.
