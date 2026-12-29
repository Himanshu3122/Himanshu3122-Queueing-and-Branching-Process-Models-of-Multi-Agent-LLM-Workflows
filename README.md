<div align="center">

<img src="docs/assets/hero-banner.svg" alt="agentq — Queueing and Branching-Process Performance Models for Multi-Agent LLM Workflows" width="100%" />

<br />

[![CI](https://img.shields.io/github/actions/workflow/status/Himanshu3122/Himanshu3122-Queueing-and-Branching-Process-Models-of-Multi-Agent-LLM-Workflows/ci.yml?style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Tests 83 Passing](https://img.shields.io/badge/Tests-83%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](#development)
[![License: MIT](https://img.shields.io/badge/License-MIT-6366F1?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Code style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-0F172A?style=for-the-badge&logo=ruff&logoColor=white)](pyproject.toml)
[![Version 1.0.0](https://img.shields.io/badge/Version-1.0.0-F59E0B?style=for-the-badge)](pyproject.toml)

<br />

**Tech Stack**

![NumPy](https://img.shields.io/badge/NumPy-%E2%89%A51.26-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-%E2%89%A51.11-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-%E2%89%A52.5-E92063?style=flat-square&logo=pydantic&logoColor=white)
![PyYAML](https://img.shields.io/badge/PyYAML-%E2%89%A56.0-CB171E?style=flat-square&logo=yaml&logoColor=white)
![Starlette](https://img.shields.io/badge/Starlette-ASGI-22D3EE?style=flat-square&logo=python&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-Server-499848?style=flat-square&logo=gunicorn&logoColor=white)
![PyArrow](https://img.shields.io/badge/PyArrow-Real%20Data-3B82F6?style=flat-square&logo=apache&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Real%20Data-150458?style=flat-square&logo=pandas&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-83%20Tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-Lint%20%26%20Format-D7FF64?style=flat-square&logo=ruff&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-CPU%20Container-2496ED?style=flat-square&logo=docker&logoColor=white)

<br />

[🧭 Overview](#overview) • [🏗️ Architecture](#architecture) • [📊 Findings](#findings) • [⚙️ Install](#installation) • [🚀 Quick Start](#quickstart) • [🔬 Experiments](#experiments) • [🔌 API & Docker](#deployment) • [🗂️ Structure](#structure) • [⚠️ Limitations](#limitations) • [🧪 Testing](#development) • [📝 Citation](#citation)

</div>

<details>
<summary><strong>📑 Full Table of Contents</strong></summary>

1. [🧭 Overview & Theoretical Foundations](#overview)
2. [🏗️ System Architecture & Analytical Pipeline](#architecture)
3. [📊 Key Findings (Synthetic & Public Real-Data Validation)](#findings)
4. [⚙️ Installation & Environment Setup](#installation)
5. [🚀 Quick Start (CLI & Python API)](#quickstart)
6. [🔬 Experiments, Datasets & Reproducibility](#experiments)
7. [🔌 HTTP API & Container Deployment](#deployment)
8. [🗂️ Repository Structure](#structure)
9. [⚠️ Limitations, Validity Flags & Troubleshooting](#limitations)
10. [🧪 Development, Testing & CI](#development)
11. [📝 Citation, Contributing & License](#citation)

</details>

> [!IMPORTANT]
> **Research Scope & Validation Provenance**  
> `agentq` provides the reference analytical models, discrete-event simulators, and experiment suites for *Queueing and Branching-Process Models of Multi-Agent LLM Workflows*:
> - **Paper & Revision Benchmarks (19 suites):** Reproduced deterministically against seeded discrete-event simulators (`results/full/`) and matched to the outputs of the earlier draft (`results/paper_reported/`) within floating-point round-off.
> - **Public Real-Data Validation (14 suites):** Evaluated across **9 public datasets** (AgentInstruct, Azure 2023 & 2024, Mooncake, BFCL-Live, Who&When, SWE-Gym, BurstGPT, and MAST) via calibration, trace-driven replay, and zero-load measured latency tests ([docs/real_data.md](docs/real_data.md)).
> - **Remaining Gap:** End-to-end queueing at shared pools *under concurrent load* in a live instrumented multi-agent deployment is not present in public datasets; treat capacity outputs above $\rho_L \ge 0.8$ or under surge-heavy arrival streams cautiously.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="overview"></a>
## 🧭 Overview & Theoretical Foundations

Operators deploying multi-agent LLM applications must size shared inference and tool worker pools to meet tail-latency service-level objectives (SLOs). Static utilization heuristics (such as $\rho = 0.7$) and naive $M/M/k$ queues fail because multi-agent traffic is generated **endogenously**:

1. **Recursive spawning:** Each root task triggers a variable number of LLM steps and optional sub-agent delegations.
2. **Bounded retries:** Step failures amplify downstream load on both LLM and tool pools without linearly increasing *successful* task throughput.
3. **Fork-join synchronization:** Parallel tool invocations create synchronization barriers where a step waits on the *maximum* of $K$ concurrent tool responses.

Given a task arrival rate $\lambda$ and a typed `SystemConfig`, `agentq` analytically computes latency distributions (`mean`, `p50`, `p95`, `p99`), end-to-end success probability ($P_s$), LLM calls per successful task ($C_s$), pool utilizations ($\rho_L, \rho_T$), stability limit ($\lambda^*$), and bottleneck pool.

### Mathematical Formulation & Module Mapping

| Mechanism | Analytical Tool | Paper Formulation | Implementation |
|---|---|---|---|
| **Spawning & sub-agent trees** | Galton–Watson branching & fixed-point recursion | Eqs. (1)–(5), (20)–(23) | [`agentq.branching`](src/agentq/branching.py), [`agentq.trees`](src/agentq/trees.py) |
| **Failures & bounded retries** | Absorbing Markov chain, closed forms | Eqs. (6)–(8) | [`agentq.structure`](src/agentq/structure.py) |
| **Shared pool contention** | $G/G/k$ approximation (Erlang-C + two-moment wait) | Eqs. (9)–(14) | [`agentq.queueing`](src/agentq/queueing.py) |
| **Parallel tool fork-join** | Maximum over fan-out PGF (`poisson` or `fixed` $K$) | Eq. (15) | [`agentq.model._join_pmf`](src/agentq/model.py) |
| **End-to-end task latency** | FFT convolutions on discretized time grid | Eqs. (16)–(19), Alg. 1 | [`agentq.grid`](src/agentq/grid.py), [`agentq.model`](src/agentq/model.py) |
| **General step-count laws** | Empirical / fixed-length `step_pmf` mixture | Post-review extension | [`WorkflowConfig.step_pmf`](src/agentq/config.py) |
| **Bursty task arrivals** | 2-state MMPP & quasi-static bracket | Eqs. (24)–(26) | [`agentq.bursts`](src/agentq/bursts.py) |
| **p99 SLO capacity planning** | Bisection search with validation derating ($\delta = 0.85$) | Eq. (27) | [`agentq.planning`](src/agentq/planning.py) |

See [docs/paper_implementation_mapping.md](docs/paper_implementation_mapping.md) for exact equation-to-symbol traceability.

### Canonical System Profiles (`configs/profiles.yaml`)

All benchmark profiles ([configs/profiles.yaml](configs/profiles.yaml), paper Table 2) share default step failure probability $p = 0.08$, retry limit $R = 1$, LLM service mean $E[S_L] = 3.0\text{ s}$ ($CV = 0.9$), and tool service mean $E[S_T] = 1.0\text{ s}$ ($CV = 1.5$):

| Profile | Architectural Archetype | Mean Steps ($\bar{n}$) | Tool Fan-Out ($K$) | LLM Pool ($k_L$) | Tool Pool ($k_T$) | Primary Bottleneck |
|---|---|---:|:---:|:---:|:---:|---|
| **`P1`** | Deep & narrow (ReAct-like) | 8 | Poisson ($\mu_K = 1.0$) | 8 | 16 | LLM pool |
| **`P2`** | Wide & shallow (planner-worker-like) | 4 | Fixed ($K = 6$) | 8 | 32 | Tool pool (wide join) |
| **`P3`** | Balanced general-purpose chain | 5 | Poisson ($\mu_K = 2.0$) | 8 | 16 | LLM pool |
| **`TREE`** | Hierarchical sub-agent delegation tree | 3 | Poisson ($\mu_K = 2.0$) | 8 | 16 | Sub-agent recursion |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="architecture"></a>
## 🏗️ System Architecture & Analytical Pipeline

<div align="center">
  <img src="docs/assets/agentq-pipeline.gif" alt="agentq analytical pipeline from workflow config and calibration to FFT convolutions, quantiles, and validity flags" width="100%" />
</div>

<details>
<summary><strong>🔍 Inspectable Architecture Diagram (Mermaid)</strong></summary>

```mermaid
flowchart LR
    CFG["SystemConfig & step_pmf<br/>(config.py, profiles.yaml)"] --> ST["structure.py<br/>Eqs. 6-10: Loads & Bounds"]
    CAL["calibration.py & datasets/<br/>MLE + Public Trace Loaders"] --> CFG
    ST --> Q["queueing.py<br/>Eqs. 11-14: G/G/k Waits"]
    Q --> M["model.py & grid.py<br/>Alg. 1: Fork-Join + FFT Convolutions"]
    M --> TR["trees.py<br/>Sub-Agent Fixed Point"]
    M --> BU["bursts.py<br/>MMPP-2 & QS Bracket"]
    M --> PL["planning.py<br/>Derated p99 Capacity Search"]
    SIM["sim/ (chain, tree, MMPP, replay)<br/>Reference & Trace Simulators"] --> EXP["experiments/<br/>19 Paper/Rev + 14 Real Suites"]
    M --> EXP
    EXP --> RES["results/<br/>paper_reported, full, real/full"]
    M --> CLI["CLI: agentq"]
    M --> API["HTTP API: Starlette ASGI"]
    V["validity.py<br/>Regime Guardrail Flags"] --> CLI & API
```

</details>

Further design notes: [docs/architecture.md](docs/architecture.md).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="findings"></a>
## 📊 Key Findings (Synthetic & Public Real-Data Validation)

> **Status.** The numbers of the current manuscript come from `revision_experiments/` and `results/real/full/`. The synthetic benchmarks and the "paper" table, figure and equation numbers in this README and in `docs/` refer to an earlier, unpublished draft. Where a statement here differs from the manuscript, the manuscript is right.

### 1. Synthetic Benchmarks of the Earlier Draft (`results/full/`)

- **Moderate-load accuracy:** For $\rho_L \le 0.8$, analytical `mean`, `p95`, and `p99` predictions stay within **2.3%, 4.6%, and 9.6%** of discrete-event simulations, with $P_s$ within **0.2 percentage points**.
- **Cost invariance theorem (Eq. 8):** Expected LLM calls per *successful* task satisfy $\mathbb{E}[C_s] = \bar{n} / (1 - p)$, independent of the retry budget $R$.
- **Quantified stress regimes:**
  - Near saturation ($\rho_L = 0.9$), tail latency is underestimated by up to **32%** (`near_saturation`).
  - Under wide fixed tool forks (`P2`, $K = 6$), synchronization errors reach **$-21.6\%$** (mean) and **$-39.6\%$** (p99).
  - Under bursty MMPP arrivals, Poisson predictions underestimate latency by more than **$2\times$**; the Poisson + quasi-static bracket enclosed simulated latency in **12/12** burst configurations.
- **Derated capacity planning ($\delta = 0.85$):** Satisfies target p99 SLOs on average while admitting **13% to 26% higher throughput** than a static $\rho = 0.7$ rule.

### 2. Real-Data Validation Across 9 Public Datasets (`docs/real_data.md`)

| Dataset | Scope & Size | Key Empirical Finding |
|---|---|---|
| **AgentInstruct** | 1,744 multi-step GPT-4 trajectories (5 environments) | Mean latency within $\pm 15\%$ on replay; geometric step law overestimates p99 by $+12\%$ to $+146\%$. Empirical `step_pmf` cuts single-environment p99 error at $\rho_L \le 0.8$ to **$-26\%$ to $+6\%$**. |
| **Azure 2023 & 2024** | 1-hr conversation (19.4k reqs) + 7-day code & chat (44.1M reqs) | Within-hour surges collapse stationary Poisson predictions at $\rho_L \ge 0.8$ (Azure 2023). On Azure 2024, stationary predictions stay within $\pm 6\%$ mean whenever $\rho_L \times \text{peak-minute ratio} < 0.95$ (Spearman $-0.90$, pooled workload). The threshold is a screen, not a guarantee: on single workloads values between 0.85 and 0.95 often hide a p99 rise above 20%. |
| **Mooncake (FAST '25)** | 1-hr tool/agent (23.6k) & conversation (12.0k) traces | Smoother than Azure 2023: model mean error stays within $\pm 11\%$ up to $\rho_L = 0.8$. Prompts average 8,596 input tokens with 55% prefix-block reuse. |
| **BFCL-Live (ICML '25)** | 1,351 real user queries (40 parallel) | 97% of queries issue 1 call; fork-join error stays within **4.5% p99** in the tool-bound regime when using Poisson $K$ + measured $E[K^2]/E[K]$. |
| **Who&When (ICML '25)** | 184 failed multi-agent runs (CaptainAgent, Magentic-One) | Code-execution failures do not cluster (Fisher $p = 0.70$), whereas re-planning failures do (AgentInstruct). Orchestrators form depth-1 stars, and ~50–54% of turns occur *after* the decisive error. |
| **SWE-Gym (ICML '25)** | 6,055 OpenHands runs (GPT-4o & Claude 3.5 Sonnet) | 78% of all LLM calls go to silent failures (wrong patches), making measured calls per resolved task **4–14× higher** than Eq. (8). Latency of resolved GPT-4o runs is within $\pm 15\%$ up to $\rho_L = 0.8$. |
| **BurstGPT (KDD '25)** | 171 days of Azure OpenAI traffic (Parts 1 & 3) | Measured GPT-4 decode speed (24–31 ms/token) matches the 25 ms/token replay model; lognormal is AIC-best across response times; failures occur in outage episodes. |
| **MAST (NeurIPS '25)** | 1,642 runs; 760 timestamped MetaGPT & ChatDev runs | First test on *measured zero-load end-to-end latency*: real frameworks run fixed-length pipelines. Empirical `step_pmf` brings p99 error from $+64\text{--}214\%$ down to **within $\pm 10\%$** in 3/5 independent-step groups. |

> [!NOTE]
> **TaskBench (NeurIPS '24)** was evaluated and deliberately excluded ([docs/real_data.md](docs/real_data.md#skipped-taskbench-neurips-2024)) because its DAG/chain topologies are synthetically sampled from author-chosen weights rather than observed agent traces.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="installation"></a>
## ⚙️ Installation & Environment Setup

### Requirements

- **Python:** `>=3.10` (CI tests `3.11`, `3.12`, and `3.13` in [.github/workflows/ci.yml](.github/workflows/ci.yml)).
- **Hardware:** CPU-only (no GPU required).
- **Package Extras ([pyproject.toml](pyproject.toml)):**
  - **Core:** `numpy>=1.26`, `scipy>=1.11`, `pydantic>=2.5`, `pyyaml>=6.0`
  - **`[api]`:** `starlette>=0.36`, `uvicorn>=0.27`
  - **`[dev]`:** `pytest>=7.4`, `ruff>=0.4`
  - **`[real]`:** `pyarrow>=14`, `tiktoken>=0.5`, `pandas>=2.0` (needed for real-dataset loaders and experiments)

<details open>
<summary><strong>🐧 Linux / macOS Setup</strong></summary>

```bash
git clone https://github.com/Himanshu3122/Himanshu3122-Queueing-and-Branching-Process-Models-of-Multi-Agent-LLM-Workflows.git agentq
cd agentq
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Choose the installation profile that matches your needs:
pip install -e .                  # Core analytical model, simulator & CLI
pip install -e ".[api]"           # + Starlette/Uvicorn HTTP REST API
pip install -e ".[api,dev]"       # + pytest & ruff development tools
pip install -e ".[api,dev,real]"  # + real-dataset loaders (pyarrow, tiktoken, pandas)
```

</details>

<details>
<summary><strong>🪟 Windows (PowerShell) Setup</strong></summary>

```powershell
git clone https://github.com/Himanshu3122/Himanshu3122-Queueing-and-Branching-Process-Models-of-Multi-Agent-LLM-Workflows.git agentq
cd agentq
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Core + API + dev + real-data extras:
pip install -e ".[api,dev,real]"
```

</details>

<details>
<summary><strong>📦 Running Without Installing / Pinned Requirements / Offline</strong></summary>

- **Run directly from repo root (`PYTHONPATH=src`):**
  - Linux/macOS: `PYTHONPATH=src python3 -m agentq --help`
  - Windows PowerShell: `$env:PYTHONPATH="src"; python -m agentq --help`
- **Pinned environments:** Exact tested versions are recorded in [requirements.txt](requirements.txt), [requirements-api.txt](requirements-api.txt), and [requirements-dev.txt](requirements-dev.txt).
- **Offline / internal mirrors:** See [docs/setup.md](docs/setup.md#offline-installs).

</details>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="quickstart"></a>
## 🚀 Quick Start (CLI & Python API)

### Command-Line Interface (`agentq`)

All six subcommands (`predict`, `simulate`, `capacity`, `run`, `compare`, `serve`) accept `--json` (where applicable) and `--profiles`:

```bash
# 1. Analytical latency, cost, and validity prediction for Profile P3 at 80% LLM utilization
agentq predict --profile P3 --rho 0.8

# 2. Machine-readable JSON prediction
agentq predict --profile P3 --rho 0.8 --json

# 3. Derated capacity search for a 150s p99 SLO (default derating = 0.85)
agentq capacity --profile P3 --p99-target 150 --derating 0.85

# 4. Seeded discrete-event reference simulation (30,000 tasks)
agentq simulate --profile P3 --rho 0.8 --tasks 30000 --seed 0
```

<details>
<summary><strong>📄 Sample CLI Output (<code>agentq predict --profile P3 --rho 0.8</code>)</strong></summary>

```text
               profile: P3
             task_rate: 0.4052
                stable: True
               rho_llm: 0.8
              rho_tool: 0.2667
          success_prob: 0.9688
    llm_calls_per_task: 5.265
     calls_per_success: 5.435
         started_steps: 4.875
                  mean: 27.11
                   p50: 19.18
                   p95: 78.48
                   p99: 120
     horizon_tail_mass: 2.828e-13
       stability_limit: 0.5065
            bottleneck: llm
        validity_flags: 1 item(s)
                        - high_utilization
```

</details>

### Python API

```python
from agentq import load_profiles, predict, rate_for_llm_utilization
from agentq.bursts import MMPP2, bracket
from agentq.model import ModelOptions
from agentq.planning import max_rate_for_p99
from agentq.trees import predict_tree

# 1. Load benchmark profiles and evaluate P3 at rho_L = 0.8
profiles = load_profiles("configs/profiles.yaml")
p3 = profiles["P3"]
arrival_rate = rate_for_llm_utilization(p3, rho=0.8)
pred = predict(p3, arrival_rate)
print(f"Mean={pred.mean:.2f}s  p99={pred.p99:.1f}s  P_s={pred.success_prob:.4f}  C_s={pred.calls_per_success:.3f}")

# 2. Override workflow step law (e.g., fixed 5-step pipeline) and batch tool arrivals
fixed_pipeline = p3.with_updates(**{"workflow.step_pmf": (0.0, 0.0, 0.0, 0.0, 1.0)})
pred_emp = predict(fixed_pipeline, arrival_rate, ModelOptions(tool_ca2="batch", fold_tail=True))
print(f"Fixed 5-step p99={pred_emp.p99:.1f}s")

# 3. Hierarchical sub-agent tree prediction (Poisson delegation m = 0.3)
tree_pred = predict_tree(profiles["TREE"], task_rate=0.25, delegation_mean=0.3)
print(f"Tree p99={tree_pred.p99:.1f}s")

# 4. Bursty arrival bracket (Poisson lower vs. quasi-static upper bound)
burst = bracket(p3, MMPP2(rate=0.2, burst_factor=4.0))
print(f"Burst p99 bracket=[{burst.poisson['p99']:.1f}s, {burst.quasi_static['p99']:.1f}s]")

# 5. Derated p99 SLO capacity sizing
cap = max_rate_for_p99(p3, target_p99=150.0, derating=0.85)
print(f"Max rate={cap.max_rate:.4f} tasks/s (bottleneck={cap.bottleneck})")
```

<details>
<summary><strong>🧪 Trace Calibration Example (<code>agentq.calibration</code>)</strong></summary>

```python
from agentq import load_profiles
from agentq.calibration import calibrate, synthetic_trace

p3 = load_profiles("configs/profiles.yaml")["P3"]
trace = synthetic_trace(p3, n_tasks=2000, seed=42)
params = calibrate(trace)

print(f"Estimated p={params.failure_prob:.4f}, n_bar={params.mean_steps:.2f}, LLM={params.llm_fit[0].family}")
```

See [docs/inference.md](docs/inference.md) and [docs/training.md](docs/training.md) for full API and calibration details.

</details>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="experiments"></a>
## 🔬 Experiments, Datasets & Reproducibility

`configs/experiments.yaml` defines **33 configurable experiments**: **19** paper and revision experiments (`EXPERIMENTS` in [paper.py](src/agentq/experiments/paper.py)) plus **14** public real-data experiments (`ALL_EXPERIMENTS` in [runner.py](src/agentq/experiments/runner.py)). Every experiment supports `--mode smoke` (fast sanity check) and `--mode full` (publication protocol).

### Quick Reproduction Commands

```bash
# Run a single experiment in smoke mode (~2–5 s) or full mode
agentq run load_sweep --mode smoke
agentq run load_sweep --mode full

# Reproduce all 19 paper/revision experiments sequentially (`results/full/`)
agentq run all --mode full

# Compare reproduced full-mode outputs against paper_reported/ (11 original experiments)
make compare
agentq compare load_sweep --summary

# Download public datasets (~1.8+ GB total; SHA-256 verified) and run real-data suites
pip install -e ".[real]"
python scripts/fetch_datasets.py
python -m agentq run real_calibration --mode full --out results/real
python -m agentq run real_mast --mode full --out results/real

# Regenerate LaTeX tables, figure data, and number macros from results/real/full/*.json
python scripts/make_paper_assets.py
```

<details>
<summary><strong>📋 Complete Experiment Matrix (19 Paper/Revision + 14 Real-Data Suites)</strong></summary>

| Tier | Experiment Name | Target / Dataset | Description |
|---|---|---|---|
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `branching` | Table 3, Fig. 4 | Total progeny, Borel tail, supercritical extinction, criticality SE |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `retries_cost` | Table 4, Fig. 5 | Cost invariance $C_s = \bar{n}/(1-p)$ across retry budgets |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `fork_join` | Fig. 6 | Parallel fan-out barrier latency vs. no-join ablation |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `load_sweep` | Table 5, Fig. 7 | Model vs. simulation across $\rho_L \in [0.1, 0.95]$ (`P1`–`P3`) |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `bottleneck` | Table 6 | High-load errors at $0.9\lambda^*$ (LLM-bound vs. tool-bound) |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `ablation` | Table 11 | Ablations: no queueing, no fork-join, no retries, mean-value |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `trees` | Table 7, Fig. 8 | Recursive sub-agent tree fixed point vs. tree simulator |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `cv_sensitivity` | Table 8 | Latency error sensitivity to LLM service CV |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `burst_failure` | Table 12 | Poisson breakdown under MMPP-2 bursty arrivals |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `burst_bracket` | Table 9 | Poisson & quasi-static latency bracket vs. simulation |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `capacity` | Table 10 | Capacity planning: $\rho = 0.7$ vs. model vs. derated ($\delta = 0.85$) |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `depth_sweep` | §7.9 text | Sensitivity of tail latency to mean workflow depth $\bar{n}$ |
| ![Paper](https://img.shields.io/badge/Paper-22D3EE?style=flat-square) | `runtime` | §7.9 text | Local wall-clock execution time: model vs. simulation |
| ![Revision](https://img.shields.io/badge/Revision-6366F1?style=flat-square) | `load_sweep_ci`, `ablation_ci` | Revision | Confidence-interval repeats for load sweeps and ablations |
| ![Revision](https://img.shields.io/badge/Revision-6366F1?style=flat-square) | `bottleneck_batch` | Revision | Tool-pool batch arrival correction (`tool_ca2="batch"`) |
| ![Revision](https://img.shields.io/badge/Revision-6366F1?style=flat-square) | `cv_sensitivity_k1`, `cv_runlength` | Revision | Single-server (`k=1`) CV sensitivity & run-length checks |
| ![Revision](https://img.shields.io/badge/Revision-6366F1?style=flat-square) | `depth_validation` | Revision | Truncated vs. `step_tail_tol` + `fold_tail` depth validation |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_calibration`, `real_validation`, `real_validation_empirical` | AgentInstruct + Azure '23 | Assumption tests & trace-driven replay (geometric vs. empirical `step_pmf`) |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_arrival_traces`, `real_validation_mooncake` | Mooncake (FAST '25) | Arrival burstiness & replay under real tool/agent and chat traces |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_fanout` | BFCL-Live (ICML '25) | Real query tool fan-out laws & `tool_ca2 = E[K²]/E[K]` |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_multiagent` | Who&When (ICML '25) | Failure clustering, depth-1 star delegation, post-error turns |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_swegym`, `real_validation_swegym`, `real_validation_swegym_empirical` | SWE-Gym (ICML '25) | Silent-failure cost factor (4–14×) & resolved-run latency replay |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_burstgpt` | BurstGPT (KDD '25) | Multi-month rate surges, outage episodes, GPT-4 token latency fit |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_mast` | MAST (NeurIPS '25) | Zero-load measured end-to-end latency & failure-mode breakdown |
| ![Real-Data](https://img.shields.io/badge/Real--Data-10B981?style=flat-square) | `real_azure2024`, `real_azure2024_empirical` | Azure 2024 (HPCA '25) | 7-day 44M-req burstiness & screening rule `rho_L * peak_ratio < 0.95` (a warning, not a guarantee) |

</details>

### Data Provenance & Result Tiers

| Directory | Provenance | Git Status |
|---|---|---|
| `results/paper_reported/` | Raw JSON outputs of the earlier, unpublished draft | Tracked (read-only reference) |
| `results/full/` | Full-mode outputs for all 19 paper & revision experiments | Tracked |
| `results/real/full/` | Full-mode outputs for all 14 real-data experiments ([docs/real_data.md](docs/real_data.md)) | Tracked |
| `results/smoke/`, `data/` | Smoke test outputs & downloaded public datasets (`fetch_datasets.py`) | Ignored in [`.gitignore`](.gitignore) |

See [docs/evaluation.md](docs/evaluation.md) and [docs/reproducibility.md](docs/reproducibility.md) for full protocol details.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="deployment"></a>
## 🔌 HTTP API & Container Deployment

`agentq` ships a stateless Starlette ASGI service ([src/agentq/api/app.py](src/agentq/api/app.py)) validated with Pydantic:

```bash
agentq serve --host 127.0.0.1 --port 8000
# Or via Makefile:
make serve
```

### API Endpoints

| Method | Endpoint | Request Body / Params | Description |
|:---:|---|---|---|
| ![GET](https://img.shields.io/badge/GET-10B981?style=flat-square) | `/health` | — | Service liveness probe and version |
| ![GET](https://img.shields.io/badge/GET-10B981?style=flat-square) | `/profiles` | — | Returns all loaded YAML system profiles |
| ![POST](https://img.shields.io/badge/POST-3B82F6?style=flat-square) | `/predict` | `{"profile": "P3", "rho_llm": 0.8}` (or inline `"system"`) | Chain latency, cost, bottleneck, and validity flags |
| ![POST](https://img.shields.io/badge/POST-3B82F6?style=flat-square) | `/predict/tree` | `{"profile": "TREE", "task_rate": 0.2, "delegation_mean": 0.3}` | Hierarchical sub-agent tree latency |
| ![POST](https://img.shields.io/badge/POST-3B82F6?style=flat-square) | `/capacity` | `{"profile": "P3", "target_p99": 150.0, "derating": 0.85}` | Maximum sustainable task rate for p99 SLO |
| ![POST](https://img.shields.io/badge/POST-3B82F6?style=flat-square) | `/bracket` | `{"profile": "P3", "rate": 0.2, "burst_factor": 4.0}` | Poisson vs. quasi-static MMPP burst bracket |

### Sample Requests & Docker Container

```bash
# Live API calls
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"profile": "P3", "rho_llm": 0.8}'

# Docker container (Python 3.12-slim, non-root user UID 10001)
docker build -t agentq:latest .
docker run -d --name agentq-api -p 8000:8000 agentq:latest
curl -s http://127.0.0.1:8000/health
```

### Environment Variables ([`.env.example`](.env.example))

| Variable | Default | Purpose |
|---|---|---|
| `AGENTQ_PROFILES` | `configs/profiles.yaml` | Profiles YAML path loaded by the HTTP API (`/app/configs/profiles.yaml` in Docker) |
| `AGENTQ_MAX_GRID_POINTS` | `60000` | Upper bound on grid points per API request to cap memory usage |
| `AGENTQ_HOST` | `0.0.0.0` | Uvicorn bind host documented in [`.env.example`](.env.example) |
| `AGENTQ_PORT` | `8000` | Uvicorn bind port documented in [`.env.example`](.env.example) |

> [!TIP]
> The HTTP API has no built-in authentication. Place it behind an authenticating reverse proxy before exposing it outside localhost (see [SECURITY.md](SECURITY.md) and [docs/deployment.md](docs/deployment.md)).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="structure"></a>
## 🗂️ Repository Structure

```text
.
├── src/agentq/
│   ├── config.py                  # Pydantic SystemConfig, WorkflowConfig (incl. step_pmf), YAML loader
│   ├── grid.py                    # Discretized time grid, FFT circular convolution, fold_tail, quantiles
│   ├── structure.py               # Eqs. 6-10: retry chains, cost invariance, pool loads, stability
│   ├── queueing.py                # Eqs. 11-14: Erlang-C, two-moment wait, response PMF
│   ├── model.py                   # Algorithm 1: chain prediction, ablations, tool_ca2, step_tail_tol
│   ├── trees.py                   # Eqs. 20-23: recursive sub-agent tree fixed-point solver
│   ├── bursts.py                  # Eqs. 24-26: MMPP-2 rates, quasi-static bracket
│   ├── planning.py                # Eq. 27: derated bisection capacity search for p99 SLOs
│   ├── branching.py               # Eqs. 1-5: Galton-Watson branching, Borel tails, Monte Carlo
│   ├── validity.py                # Automated regime diagnostics & warning flags
│   ├── calibration.py             # MLE + AIC trace parameter estimators
│   ├── datasets/                  # Loaders for 9 public datasets + SHA-256 fetcher & token latency
│   ├── sim/                       # Discrete-event simulators (chain, tree, MMPP arrivals, replay)
│   ├── experiments/               # 19 paper/revision + 14 real-data experiment runners & compare
│   ├── api/app.py                 # Starlette ASGI HTTP API
│   └── cli.py                     # CLI entry point (`agentq`)
├── configs/
│   ├── profiles.yaml              # P1, P2, P3, and TREE profile definitions
│   └── experiments.yaml           # Sweep grids, seeds, and full/smoke configs for all 33 suites
├── results/
│   ├── paper_reported/            # Raw JSON outputs of the earlier, unpublished draft
│   ├── full/                      # Full-mode outputs for 19 paper & revision experiments
│   └── real/full/                 # Full-mode outputs for 14 real-data experiments
├── scripts/
│   ├── smoke_test.py              # Standalone fast end-to-end verification script
│   ├── fetch_datasets.py          # SHA-256 verified downloader for public real datasets
│   └── make_paper_assets.py       # Generates LaTeX tables, figure CSVs, and macros from real results
├── tests/
│   ├── unit/                      # test_core_math.py, test_model_components.py, test_real_data.py, test_step_law.py
│   ├── integration/               # test_pipeline.py, test_reference_regression.py (API + bit-exact checks)
│   └── smoke/                     # test_cli.py end-to-end CLI tests
├── docs/                          # architecture, assumptions, deployment, evaluation, inference, real_data, ...
├── .github/workflows/ci.yml       # GitHub Actions CI across Python 3.11, 3.12, 3.13
├── pyproject.toml                 # Package metadata, optional extras, Ruff config
├── pytest.ini                     # Pytest testpaths & pythonpath configuration
├── Makefile                       # Build, lint, test, smoke, reproduce, compare, docker targets
├── Dockerfile                     # Non-root CPU container for Starlette API
├── CHANGELOG.md                   # Release & post-review revision changelog
└── CITATION.cff                   # Machine-readable scholarly citation metadata
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="limitations"></a>
## ⚠️ Limitations, Validity Flags & Troubleshooting

### Modeling & Empirical Boundaries

1. **No live loaded-pool queueing traces:** Public datasets validate workflow structure, fan-out, failure patterns, zero-load multi-agent latency (MAST), and arrival streams (Azure/Mooncake/BurstGPT), whereas shared-pool queueing under concurrent agent load is validated via trace-driven simulation (`agentq.sim.replay`).
2. **High-load & wide-fork approximations:** At $\rho_L \ge 0.9$, $G/G/k$ tail approximations underestimate p99 by up to **32%**; under wide fixed tool forks (`P2`, $K = 6$), join underestimation reaches **$-39.6\%$** p99.
3. **Unmodeled production effects:** Continuous request batching (vLLM/TensorRT-LLM), KV-cache prefix reuse (55% in Mooncake), within-run context growth / step-correlated service times (SWE-Gym, ChatDev), and silent-failure cost inflation (4–14× in SWE-Gym).
4. **Automated Validity Flags ([`agentq.validity`](src/agentq/validity.py)):** Predictions attach non-blocking warning codes when parameters leave tested regimes: `unstable`, `near_saturation`, `high_utilization`, `tool_bound`, `llm_cv_outside_tested`, `tool_cv_untested`, `delegation_outside_tested`, and `bursty_arrivals`.

### Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| `error: profiles file not found: configs/profiles.yaml` | CLI invoked outside repository root | `cd` to repository root or pass `--profiles /path/to/profiles.yaml` |
| `ModuleNotFoundError: No module named 'agentq'` | Package not installed or `PYTHONPATH` unset | Run `pip install -e .` or set `PYTHONPATH=src` (use `pytest` for tests) |
| `the API needs the 'api' extra` | Missing `starlette` / `uvicorn` | Run `pip install -e ".[api]"` |
| `pandas` skipped or import error on BurstGPT | Missing `[real]` extra | Run `pip install -e ".[real]"` |
| `stable: false`, latencies are `None` | Pool utilization $\rho_L \ge 1$ or $\rho_T \ge 1$ | Reduce arrival rate or increase server counts (`k_L`, `k_T`) |
| `horizon_tail_mass` noticeably $> 0$ | Grid horizon (`dt * points`) truncates tail | Increase `--points` (e.g. `60000`), increase `--dt`, or use `ModelOptions(fold_tail=True)` |
| `agentq compare` refuses smoke output | Only `full`-mode outputs match paper baselines | Re-run with `--mode full` before comparing |

Additional details: [docs/assumptions.md](docs/assumptions.md) and [docs/troubleshooting.md](docs/troubleshooting.md).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="development"></a>
## 🧪 Development, Testing & CI

The CI pipeline ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs Ruff lint/format checks, `pytest` unit/integration/smoke suites, and the standalone smoke script across **Python 3.11, 3.12, and 3.13**:

```bash
# 1. Lint and formatting check
ruff check src tests scripts
ruff format --check src tests scripts

# 2. Full automated test suite (83 tests via pytest.ini)
pytest -q

# 3. Standalone 9-check smoke verification
python scripts/smoke_test.py

# 4. Alternative unittest runner (requires PYTHONPATH=src or editable install)
PYTHONPATH=src python -m unittest discover -s tests/unit -t .
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="citation"></a>
## 📝 Citation, Contributing & License

If you use `agentq` in academic research or capacity benchmarks, please cite:

```bibtex
@article{agentq2026,
  title   = {Queueing and Branching-Process Models of Multi-Agent LLM Workflows: Latency, Failure, and Cost Prediction from Workflow Structure},
  author  = {Author Name},
  journal = {Manuscript},
  year    = {2026},
  note    = {Reference implementation available at https://github.com/Himanshu3122/Himanshu3122-Queueing-and-Branching-Process-Models-of-Multi-Agent-LLM-Workflows}
}
```

- **Machine-readable citation:** [CITATION.cff](CITATION.cff)
- **Community & security:** [CONTRIBUTING.md](CONTRIBUTING.md) • [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) • [SECURITY.md](SECURITY.md)
- **License:** [MIT License](LICENSE)

<div align="center">
  <br />
  <img src="docs/assets/footer-banner.svg" alt="agentq footer banner" width="100%" />
</div>
