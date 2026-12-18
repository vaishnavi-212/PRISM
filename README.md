# PRISM

## Live simulator

The [local dashboard](http://localhost:8080/) and [animated simulator](http://127.0.0.1:8081/) share a simulation. The sign-in page, Overview and Live scheduler include the shared controls. Both views can pause automatic arrivals, change the interval (1, 3 or 6 seconds) and inject a chosen workload at 10–100% load even while paused. A manual injection advances one simulation step. All local tabs share changes. Restarting the service resets the history. The original authenticated pod form and Kubernetes placement remain separate. Rebuild the dashboard with `docker compose up -d --build web` when installing these changes.

Run `make live` with Docker Desktop and open [the simulator](http://127.0.0.1:8081/). It starts with 12 placements and continues every three seconds even with the browser closed. The local service requires no login or manual uploads. It cycles through seven workloads, rotates stressors, retires pods and selects a feasible node by projected resource pressure. The independent panel replays held-out Gavel candidates through the approved GPU model. Simulation never feeds training. Stop just this service with `docker compose -f compose.live.yml stop`.

## Automated physical benchmark pipeline

Run `make pipeline` after installing the backend dependencies, or `make pipeline-docker` with Docker Compose. The pipeline verifies Stanford Gavel physical profiles, trains or reuses four GPU slowdown models, evaluates held-out job pairs, tests fallback and publishes a read-only candidate ranker. See the [runbook and source audit](docs/physical.md) and [recorded container run](docs/physical-run.json).

The Kubernetes P99 extender and the simulation demo below use separate model registries. A successful physical benchmark run does not activate a P99 checkpoint.

**Predictive Interference-aware Scheduling for Multi-tenant clusters**: workload interference prediction and interference-aware scheduling for Kubernetes.

![Overview page](docs/screenshots/overview.png)

Cloud Computing course project · Team: Vaishnavi K (117), Shreenidhi (110), Suhas (122), Adarsh · Guide: Dheeraj Kumar Sir

---

## Contents

1. [Overview and objectives](#1-overview-and-objectives)
2. [Problem statement and proposed solution](#2-problem-statement-and-proposed-solution)
3. [System architecture](#3-system-architecture)
4. [Cloud computing concepts demonstrated](#4-cloud-computing-concepts-demonstrated)
5. [Technologies and tools](#5-technologies-and-tools)
6. [Directory structure](#6-directory-structure)
7. [Installation and setup](#7-installation-and-setup)
8. [Environment configuration](#8-environment-configuration)
9. [Running the application](#9-running-the-application)
10. [Testing the features](#10-testing-the-features)
11. [Cloud deployment (AWS)](#11-cloud-deployment-aws)
12. [Limitations and future enhancements](#12-limitations-and-future-enhancements)

**What is real and what is simulated.** Every software component in this repository is real and has been run: the API, worker pool, ML pipeline with four models, predictor/scheduler extender, database, object storage, real-time dashboard and CI configuration. The one thing that needs real cloud machines is *measuring* interference on EC2 nodes. That runs through the **Kubernetes backend**. It reuses our original collector and the original Prometheus queries, but it has not been run here because no cluster was available. To run the whole platform on a laptop, a **cluster simulator** (`src/simcluster`) stands in for the AWS nodes. Every screen and every number produced in local mode is labelled *simulation*. Section 12 lists exactly what has and has not been executed.

---

## 1. Overview and objectives

When several tenants share a Kubernetes cluster, the default scheduler places pods only by their CPU/memory *requests*. A latency-sensitive service placed next to a cache- or memory-bandwidth-hungry batch job can see its P99 latency double even though the node looks half empty. This project predicts that slowdown **before** a pod is placed and uses the prediction inside the scheduler.

| # | Objective | Status |
|---|---|---|
| O1 | Repeatable interference measurement pipeline (experiments → runs → versioned datasets) | Implemented. Simulator backend tested; Kubernetes backend implemented, not run here |
| O2 | Four predictors (A–D) behind one interface, compared on three protocols | Implemented and tested |
| O3 | Prediction used inside kube-scheduler via an HTTP extender, fail-open | Implemented and tested (extender p95 ≈ 4–8 ms locally) |
| O4 | Show placements improve vs. the default scheduler | Online A/B implemented. Simulation result in §10 |
| O5 | Secure, observable cloud system | Implemented: JWT + RBAC, audit log, TLS ingress, NetworkPolicies, IaC, Prometheus metrics, alerts |
| O6 | Professional engineering process | CI/CD workflows, tests (79 backend + 5 frontend + E2E + browser), migrations, linting |

## 2. Problem statement and proposed solution

> Predict, before a pod is placed, how much its P99 latency will slow down on each candidate node in a shared Kubernetes cluster, using only signals available on ordinary cloud VMs (pressure-stall information, run-queue delay, resource usage), and use that prediction with a calibrated upper bound to steer the scheduler away from harmful placements, including for applications the model has never seen.

**Slowdown** = P99 when co-located ÷ P99 when alone on the same node type at the same load. 1.00 means no interference.

How the solution addresses the research gaps from our literature study:

| Gap | What PRISM does |
|---|---|
| G1 placement-time prediction | The predictor is a kube-scheduler **extender** called inside the scheduling cycle (`/extender/prioritize`) |
| G2 unseen tenants | Each workload gets a **fingerprint** from a short probe: a solo run plus four micro-stressors (CPU, memory bandwidth, cache, disk). The `loao` protocol holds out whole applications |
| G3 call-graph awareness | **Model C** runs GraphSAGE over a microservice call graph (Online Boutique, 11 services) plus Deep Sets over neighbours |
| G4 changing load | Load fraction is a feature, intervals are calibrated with split-conformal prediction, and a Page-Hinkley drift detector runs on measured placement outcomes (shown on the Overview page) |
| G5 dataset | Every campaign becomes an immutable, versioned Parquet dataset in S3 |
| G6 no hardware counters | Features are PSI (`/proc/pressure`), schedstat run-queue wait, cAdvisor usage. A feature-level ablation (`no_psi`, `fingerprint_only`) is built in |

**Two-way interference.** Each candidate node is scored by its *cost*: the incoming pod's own predicted slowdown (if it is latency-sensitive) **plus** the extra slowdown it would cause the latency-sensitive pods already on that node. This was added after end-to-end testing showed that steering only the incoming pod left noisy batch pods free to land next to busy services. Score sent to the scheduler is `round(10 × (1 − min(cost/2, 1)))`, so 10 means no harm and 0 means a total extra slowdown of 2× or more.

## 3. System architecture

![System overview](docs/images/overview.png)

*Offline loop (A): measure → dataset → train → registry. Online loop (B): new pod → kube-scheduler → extender → score → bind. Feedback (C): decisions and measured outcomes are stored and become training data.*

![Layered architecture](docs/images/arch.png)

| Component | Code | Role |
|---|---|---|
| Control-plane API | `src/api` | FastAPI: REST `/api/v1/*` and WebSocket `/api/v1/ws/events`. Handles auth, RBAC, CRUD, job launching, model activation, presigned downloads, audit |
| Worker pool | `src/worker` | Stateless queue consumers (`SELECT … FOR UPDATE SKIP LOCKED`) with heartbeats, stale-job recovery and retries. In Kubernetes they can also run as one Job per task (`PRISM_JOB_LAUNCHER=k8s-job`) |
| Experiment runner | `src/runner` | Expands a plan into runs (solos first, shuffled). Resumable through a unique `(experiment, run_key)`. Backends: `sim` and `kubernetes` (reuses the original collector in `src/runner/k8s`) |
| ML pipeline | `src/prism_ml` | Shared feature builder (same code for training and serving), protocols, metrics, conformal calibration, drift detection, models A–D, bundle format |
| Predictor | `src/predictor` | kube-scheduler extender. Caches (pods 5 s, signals 10 s, fingerprints 60 s), hot-swaps models, writes decisions asynchronously, exposes `/metrics` and `/explain`, falls back to neutral scores |
| Second scheduler | `deploy/k8s/60-scheduler.yaml` | Stock kube-scheduler with profile `prism-scheduler` and extender weight 5, `ignorable: true`, `httpTimeout: 2s` |
| Dashboard | `web/` | React + TypeScript with live updates over WebSocket, light and dark theme, charts in ECharts. Pages: overview, workloads, experiments, runs, datasets, models, live scheduler, decisions, online A/B, jobs, admin (see §9) |
| Simulated cluster | `src/simcluster` | Local stand-in for the AWS nodes and the API server. Follows kube-scheduler semantics (filter, NodeResourcesFit, BalancedAllocation, extender call) |
| Data | PostgreSQL + S3 | 14 tables with Alembic migrations (see `src/prism_core/models.py`). Parquet datasets and model artifacts in S3 |

More diagrams: [AWS deployment](docs/images/deploy.png), [scheduling sequence](docs/images/sequence.png), [data flow](docs/images/dataflow.png), [CI/CD](docs/images/cicd.png). API reference: [`docs/openapi.json`](docs/openapi.json), or browse it live at `/api/v1/docs`.

## 4. Cloud computing concepts demonstrated

| Concept | Where in this repository |
|---|---|
| **IaaS** | EC2 instances, VPC, subnets, security groups and Elastic IP, all created by Terraform (`infra/terraform/compute.tf`, `network.tf`, `security.tf`) |
| **PaaS / managed services** | Amazon RDS PostgreSQL (`database.tf`: encrypted, TLS forced, backups, private subnets) and Amazon S3 (`storage.tf`: versioning, SSE, lifecycle, no public access) |
| **SaaS** | The platform itself is a multi-user web application: role-based access over HTTPS, nothing installed by users |
| **Deployment models** | **Public cloud**: AWS (`infra/`, `deploy/k8s`). **Private cloud on your own hardware**: the same images with Docker Compose and a local S3-compatible store (`docker-compose.yml`), or k3s/kind on local machines (`deploy/kind-config.yaml`). The application code is identical in both; only configuration differs |
| **Virtualisation and containers** | VMs (EC2), containers (`Dockerfile`, `web/Dockerfile`), orchestration (k3s/Kubernetes). The whole project is about contention between co-located containers on shared VMs |
| **Multi-tenancy** | Namespaces (`prism-system`, `prism-lab`), resource requests vs. actual usage, interference between tenants, RBAC between users |
| **Distributed computing** | Stateless API and predictor replicas, a horizontally scalable worker pool with a lock-free queue (SKIP LOCKED), event fan-out with PostgreSQL LISTEN/NOTIFY to WebSockets |
| **Load balancing** | Traefik ingress across API replicas; Kubernetes Services spread requests over pods; the scheduler extender is itself a load-placement policy |
| **Scalability and elasticity** | HorizontalPodAutoscaler on API and predictor (2→4), worker replicas, one Terraform variable to add nodes, keyset pagination, caches in the extender |
| **Fault tolerance and availability** | Fail-open extender (tested by killing the predictor), PodDisruptionBudgets, rolling updates with `maxUnavailable: 0`, resumable experiments, job retries and stale-heartbeat recovery, model validation before hot-swap, RDS backups |
| **Security** | Argon2id passwords, 15-minute JWTs, rotating refresh tokens, 3 roles, login rate limit, audit log, RFC 9457 errors, security headers, TLS via cert-manager, default-deny NetworkPolicies, least-privilege ServiceAccounts, IMDSv2, no SSH (SSM Session Manager), secrets in SSM Parameter Store, image/SAST/secret scanning in CI |
| **Monitoring and logging** | Prometheus metrics on every service, kube-prometheus-stack with PSI/schedstat collectors, alert rules (`deploy/k8s/70-monitoring.yaml`), structured JSON logs with request IDs, live dashboard |
| **Infrastructure as Code and automation** | Terraform for AWS, GitOps with Argo CD (app of apps), GitHub Actions for CI, image builds, scans and tag bumps, Alembic migrations run as a pre-sync Job |
| **Cost management** | AWS Budgets alerts at 50/80/100 %, S3 gateway endpoint instead of a NAT gateway, single-AZ RDS, fixed-performance instances only where measurements need them |

## 5. Technologies and tools

| Layer | Choice |
|---|---|
| Backend | Python 3.12, FastAPI, SQLAlchemy 2, Alembic, Pydantic v2, psycopg 3, PyJWT, argon2-cffi, boto3, prometheus-client |
| ML | scikit-learn (GP, NNLS via SciPy), LightGBM, PyTorch (Deep Sets + GraphSAGE written directly in PyTorch), pandas, pyarrow |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS 4, TanStack Query, React Router, ECharts, lucide icons, Inter font |
| Data | PostgreSQL 16 (RDS in the cloud), S3 (a local moto S3 server in Compose and native runs) |
| Platform | k3s, kube-scheduler extender, Traefik, cert-manager, kube-prometheus-stack, Argo CD |
| Cloud | AWS: EC2, VPC, RDS, S3, IAM, SSM, Budgets. Terraform |
| Quality | pytest, moto, vitest, Testing Library, Playwright, ruff, Bandit, Trivy, gitleaks, Semgrep, kubeconform |

## 6. Directory structure

```
prism-scheduler/
├── src/
│   ├── api/              control-plane API (routers, security, schemas, pagination, job launcher)
│   ├── worker/           queue worker and job handlers (probe, experiment, dataset, train, outcomes, ab_test)
│   ├── runner/           experiment plans, execution, backends (sim + kubernetes)
│   │   └── k8s/          original collector code: kubectl wrapper, manifests catalogue, PromQL client
│   ├── prism_ml/         features, evaluation protocols, conformal, drift, bundle, models/{a,b,c,d}
│   ├── predictor/        scheduler extender service and cluster-state sources
│   ├── simcluster/       interference simulator and simulated cluster service (LOCAL SIMULATION)
│   ├── evaluation/       online A/B driver and cluster clients
│   └── prism_core/       settings, database schema, storage, events, logging, seed
├── migrations/           Alembic migrations
├── web/                  React dashboard (+ Dockerfile, nginx.conf)
├── workloads/            target/neighbour/load-generator images and Kubernetes templates
├── deploy/
│   ├── k8s/              manifests for AWS (namespaces, RBAC, services, HPA, PDB, ingress, NetworkPolicies, scheduler, alerts)
│   ├── argocd/           GitOps applications (root, cert-manager, monitoring, app)
│   ├── monitoring/       kube-prometheus-stack values (PSI + schedstat collectors)
│   ├── bootstrap.sh      one-time cluster bootstrap on the control node
│   └── gen_manifests.py  generates the service manifests from one template
├── infra/terraform/      AWS infrastructure as code
├── notebooks/            Google Colab notebook (same pipeline code)
├── tests/                backend, pipeline, simulator, predictor, worker and deployment-config tests
├── scripts/              dev-up/dev-down, e2e_demo.py, ui_smoke.py
├── docs/                 diagrams, OpenAPI specs, screenshots, last end-to-end run log
├── docker-compose.yml    full local stack in containers (private-cloud mode)
├── Dockerfile            backend image (api / worker / predictor / simcluster)
└── .github/workflows/    ci.yml, security.yml, release.yml
```

## 7. Installation and setup

Requirements: Python 3.11+ (3.12 recommended), Node.js 20+, PostgreSQL 16. Docker is optional.

### Option A: Docker Compose (simplest)

```bash
docker compose up --build
# dashboard http://localhost:8080   API docs http://localhost:8000/api/v1/docs
```

### Option B: native processes (this is how the project was tested)

```bash
# 1. PostgreSQL (Ubuntu example)
sudo apt install postgresql-16
sudo -u postgres psql -c "CREATE ROLE prism LOGIN PASSWORD 'prism' CREATEDB;" -c "CREATE DATABASE prism OWNER prism;" -c "CREATE DATABASE prism_test OWNER prism;"

# 2. Python dependencies (CPU-only PyTorch keeps the install small)
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-dev.txt

# 3. Dashboard
cd web && npm install && npm run build && cd ..

# 4. Configuration
cp .env.example .env          # defaults work for local use

# 5. Start everything: moto S3 server, migrations, seed, simcluster, predictor, API, 2 workers, dashboard
./scripts/dev-up.sh           # stop with ./scripts/dev-down.sh; logs in .run/*.log
```

If you ran an older copy of this project with Docker Compose, its database volume still has the old users. Run `docker compose down -v` once before `docker compose up --build`.

Default logins (change them). On a local or Compose run the sign-in page also shows one-click buttons for these accounts: `admin@prism.local / admin-change-me`, `researcher@prism.local / researcher-pass`, `viewer@prism.local / viewer-pass`.

## 8. Environment configuration

All settings are environment variables (`src/prism_core/settings.py`). `.env.example` documents every one.

| Variable | Meaning |
|---|---|
| `PRISM_DATABASE_URL` | PostgreSQL URL (`postgresql+psycopg://…`) |
| `PRISM_S3_BUCKET`, `PRISM_S3_ENDPOINT` | Bucket, and endpoint for the local moto S3 server (leave the endpoint empty on AWS: the instance profile provides credentials) |
| `PRISM_JWT_SECRET` | Signing key for access tokens (long random string) |
| `PRISM_ADMIN_EMAIL`, `PRISM_ADMIN_PASSWORD` | First admin created by `python -m prism_core.seed` |
| `PRISM_CLUSTER_BACKEND` | `sim` (local simulator) or `kubernetes` |
| `PRISM_SIMCLUSTER_URL`, `PRISM_SIM_NODES` | Simulated cluster address and its nodes (`exp-1=m5.large,exp-2=c5.large`) |
| `PRISM_PREDICTOR_URL` | Where the API reaches the predictor |
| `PRISM_PROMETHEUS_URL` | Prometheus for the Kubernetes backend and predictor |
| `PRISM_JOB_LAUNCHER` | `queue` (worker pool) or `k8s-job` (one Kubernetes Job per task) |
| `PRISM_SIM_SECONDS_PER_RUN` | Wall time per simulated run (0 = instant, 1 = watch progress live) |

Secrets are never committed. On AWS they live in SSM Parameter Store and become the `prism-secrets` Kubernetes Secret (`deploy/bootstrap.sh`).

## 9. Running the application

### The dashboard

| Page | What you see |
|---|---|
| **Overview** | KPI cards with a decision sparkline, a cluster map (PSI rings and pod chips per node), CPU pressure over time, a live decision stream, the model leaderboard, the drift detector and the last A/B result |
| **Workloads** | Sensitivity map of every target against the four micro-stressors; click a workload for its radar profile, usage and (for Online Boutique) an interactive service call graph |
| **Experiments** | Campaign cards with progress rings, a planner that shows the run count and time estimate before you create anything |
| **Runs** | Interference heatmap (targets × neighbour mixes, filterable by node), slowdown histogram, per-target table, full run log |
| **Datasets** | One card per frozen version with its slowdown histogram, row counts and a Parquet download |
| **Models** | Family cards A–D, a radar comparing the best model of each family, the leaderboard, and a drawer with predicted-vs-measured scatter and per-fold bars |
| **Live scheduler** | Submit a pod and watch Pod → Filter → Score → Bind; stacked bars show NodeResourcesFit, BalancedAllocation and the PRISM extender per node; *Explain scores* shows own slowdown vs harm to existing pods |
| **Decisions** | Predicted vs measured scatter (inside/outside the 90 % bound), extender latency per call, and a drawer per decision |
| **Online A/B** | Per-pod dumbbell chart (default → PRISM) and the cumulative distribution of slowdown for both schedulers |
| **Jobs / Admin** | Queue by kind and status; users, roles and the audit log |

The moon/sun button in the top bar switches between light and dark theme. Screenshots of every page are in [`docs/screenshots`](docs/screenshots).

| | |
|---|---|
| ![Runs](docs/screenshots/runs.png) | ![Live scheduler](docs/screenshots/scheduler-interaction.png) |
| ![Models](docs/screenshots/models.png) | ![Dark theme](docs/screenshots/dark-overview.png) |

### A typical session

A typical session in the dashboard (`http://localhost:8080`, log in as researcher or admin):

1. **Workloads** → *Probe all without fingerprint*. Each workload gets a fingerprint (usage plus micro-stressor sensitivities).
2. **Experiments** → choose targets, neighbour mixes, load levels and nodes → *Create* → *Start*. Progress updates live. You can pause, resume or cancel, and a resumed campaign skips runs that are already done.
3. **Datasets** → select the experiment → *Build dataset*. This writes an immutable Parquet version to S3 (downloadable through a presigned link).
4. **Kubernetes measurements only.** Simulator and unversioned legacy datasets are rejected for P99 training. For the standalone GPU benchmark use `make pipeline`. With a freshly built Kubernetes dataset, **Models** → *Train all four* → compare the leaderboard on *leave one application out*, *leave one node out* and *random split* → open a model to see predicted vs. measured values and per-fold metrics → *Activate*. The predictor picks the new model up without a restart.
5. **Live scheduler** → submit pods with `prism-scheduler` or `default-scheduler`, use *Explain scores* to see each node's own slowdown, harm to existing pods and the biggest feature contributions, then compare the scheduler's score breakdown.
6. **Decisions** shows every extender call with the measured outcome. **Online A/B** compares both schedulers on the same arrival sequences. **Admin** manages users and shows the audit log.

The whole flow can also be run from the command line against running services: `python scripts/e2e_demo.py`.

## 10. Testing the features

| Suite | Command | What it covers | Last result |
|---|---|---|---|
| Backend unit + integration | `pytest` | Pipeline, models A–D, conformal coverage, drift, protocol leakage, simulator physics, API auth/RBAC/validation, the full probe → experiment → dataset → train → activate workflow, worker queue (SKIP LOCKED, retries, stale recovery), predictor (fail-open, scoring, async decisions), online A/B, deployment-config checks | **79 passed** |
| Frontend | `cd web && npm test && npm run build` | Formatting, components, role checks; TypeScript build | **5 passed**, build OK |
| End-to-end | `python scripts/e2e_demo.py --predictor-pidfile .run/predictor.pid` | Real processes over HTTP and WebSocket, including killing the predictor to test fail-open | **all checks passed** ([log](docs/e2e-run.log)) |
| Browser | `playwright install chromium` once, then `python scripts/ui_smoke.py` | Logs in, opens all 11 pages, resets the cluster and submits a pod, switches to dark mode, opens a workload's call graph, checks the viewer sees a read-only UI, saves screenshots | **passed** ([screenshots](docs/screenshots)) |
| Lint / SAST | `ruff check src tests scripts deploy`, `bandit -r src -ll` | Style, bugs, security patterns | clean |
| Migrations | `alembic upgrade head && alembic downgrade base && alembic upgrade head` | Schema round trip | OK |

**Results from the last end-to-end run. These are SIMULATED numbers.** The dataset was a 966-run campaign on the simulator: 7 targets × 10 neighbour mixes × 3 loads × 2 nodes.

| Model (leave-one-application-out) | MAE | Spearman | Pairwise placement accuracy | 90 % interval coverage | Train time |
|---|---|---|---|---|---|
| A Sensitivity-pressure (8 params) | 0.110 | 0.88 | 89.4 % | 90.9 % | 0.5 s |
| B LightGBM + conformal | 0.119 | 0.85 | 89.3 % | 86.9 % | 2.1 s |
| C Deep Sets + GNN | 0.094 | 0.85 | 90.4 % | 79.1 % | 47 s |
| D Gaussian process | 0.095 | 0.90 | 90.0 % | 90.0 % | 36 s |

Online A/B on the simulated cluster: 30 arrival sequences, 90 latency-sensitive pods, the same sequences placed by both schedulers.

| | Default scheduler | PRISM (prism-scheduler) |
|---|---|---|
| Mean P99 slowdown | 1.74× | 1.59× (−8.4 %) |
| p95 P99 slowdown | 2.67× | 2.40× (−10.3 %) |
| Pods better / same / worse | | 47 / 0 / 43 |
| SLO violations (slowdown > 1.3×) | 75.6 % | 75.6 % (no change) |
| Wilcoxon signed-rank (paired) | | p ≈ 0.018 |

Extender latency stayed around 4–6 ms at p95, there were no fallbacks while the predictor was up, and pods kept scheduling after the predictor was killed.

How to read these honestly:

- The simulator is our own model of contention, so these numbers show the **system works end to end**. They are not evidence about real hardware.
- All four models end up close. The simple 8-parameter model A matches the deep model C because the simulator is smooth.
- Model C's intervals under-cover (79 % against a 90 % target) when whole applications are held out. Conformal calibration assumes exchangeable data, which leave-one-application-out breaks.
- In simulation, the `no_psi` ablation loses nothing, because neighbour fingerprints already explain the pressure. On real VMs, background load from outside our pods is only visible through PSI, so this ablation must be repeated on AWS.
- With only two nodes many pods have no better choice, which limits the possible gain. The SLO violation rate did not move, because most pods are already above 1.3× on either node.
- The *PRISM pick* shown on the Decisions page is the node the extender scored highest. kube-scheduler adds its own resource scores before binding, so the bound node can differ; the Live scheduler page shows both.

## 11. Cloud deployment (AWS)

Prerequisites: AWS credentials (AWS Academy Learner Lab works: use `us-east-1`/`us-west-2` and the provided `LabInstanceProfile`), Terraform ≥ 1.6, a GitHub repository with Actions enabled, and a DNS name for the dashboard.

```bash
# 1. Infrastructure (VPC, 4 EC2 nodes running k3s, RDS, S3, SSM parameters, budget)
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars   # set name, budget_email, admin_email
terraform init && terraform plan -out tf.plan && terraform apply tf.plan
terraform output -json > ../../outputs.json
# point your DNS name (e.g. prism.example.org) at `terraform output dashboard_ip`

# 2. Images: push to GitHub main, and release.yml builds, scans and pushes to GHCR,
#    then commits the new tags to deploy/k8s/kustomization.yaml.
#    Before the first push, replace CHANGE-ME / prism.example.org in deploy/ with your repo and domain.

# 3. Bootstrap the cluster (once), through SSM. There is no SSH.
aws ssm start-session --target $(terraform output -raw control_instance_id)
#   copy outputs.json to the control node, then: git clone <repo> && sudo bash deploy/bootstrap.sh outputs.json
#   This creates prism-secrets from SSM and installs Argo CD; Argo CD then installs cert-manager,
#   kube-prometheus-stack and the application, and runs migrations as a pre-sync Job.

# 4. Use it: https://prism.example.org  (admin password: SSM parameter /<name>/admin_password)
#    Real experiments: create experiments with backend "kubernetes" in the dashboard.
#    Capacity per target (requests/s) goes in workloads.resources.capacity_rps.

# 5. Stop paying when idle
aws ec2 stop-instances --instance-ids <ids from terraform output>   # or: terraform destroy
```

Cost estimate: four m5/c5.large instances (about USD 0.09/h each) plus the smallest RDS class. If you stop instances when idle, that comes to roughly USD 40–70 for a nine-day build. Check current prices and your lab credit first.

Learner Lab notes: IAM roles cannot be created there, so keep `create_iam = false`. Session credentials expire, so refresh them before running Terraform. Instances stop when a lab session ends, and the experiment runner resumes where it stopped.

## 12. Limitations and future enhancements

**Not executed in this environment.** The container registries and the AWS, Terraform and Kubernetes download sites were not reachable from the build machine, so:

- Docker images have not been built. Terraform has only been parsed (`tests/test_deploy.py`): `terraform validate` runs in CI. Kubernetes manifests have been parsed and checked statically: kubeconform runs in CI.
- The Kubernetes measurement backend, `KubeSource` in the predictor and `deploy/bootstrap.sh` have not been run against a cluster. They reuse the original, previously written collector and PromQL code, which also has not yet run on AWS.
- All model and A/B numbers above come from the simulator.

**Known limitations**
- On a real cluster, **online A/B** and **placement-outcome measurement** need a load generator per live pod. Here they run on the simulated cluster, and real-cluster measurements come from experiment campaigns (`POST /abtests` returns 501 on the Kubernetes backend).
- Online Boutique exists only in the simulator. On AWS it must be deployed from the upstream manifests, and its call graph entered as the workload's fingerprint graph.
- The extender sees one pod at a time, so greedy placement can be suboptimal for batches. Already-running pods are never moved (no descheduler).
- Model bundles are pickles. They are only loaded from our own versioned bucket, written by the training job.
- The login rate limiter is per process. Behind several API replicas the effective limit is multiplied, so a shared store such as Redis or the database would fix this.

**Future work**
- A native Go scheduler-framework plugin to remove the HTTP hop.
- A descheduler for pods that become victims after placement.
- Per-container PSI from kubelet (`KubeletPSI`).
- Online retraining triggered by the drift detector.
- Multi-cluster support and EKS once the budget allows.
- OpenTelemetry tracing.

**Changes from the blueprint, decided while building and testing**
- Node score uses total cost (own slowdown plus harm to existing pods), and the score range was widened from 2× to 3×.
- A worker pool with a database queue is the default job launcher. One Kubernetes Job per task remains an option.
- Three tables were added: `jobs`, `ab_tests` and `refresh_tokens`.
- The A/B default is 3 neighbours per sequence.
- The simulator was added for local, testable runs.
- The simulated cluster used to hold its lock while calling the extender. The extender reads cluster state back from the simulator, so cache misses waited for its 1 s timeout (1–2 s decisions). The lock is now released during the call; decisions take 4–10 ms.
