# AB Causal Bench — A/B Testing, CUPED & Uplift Workbench

[![CI](https://github.com/omid511/ab-causal-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/omid511/ab-causal-bench/actions/workflows/ci.yml)
[![CD](https://github.com/omid511/ab-causal-bench/actions/workflows/cd.yml/badge.svg)](https://github.com/omid511/ab-causal-bench/actions/workflows/cd.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AB Causal Bench** is an end-to-end experimentation and causal inference workbench built around the four failure modes that silently break product and growth decisions: high metric variance (solved via CUPED), randomization bugs & guardrails (SRM + Delta-Method ratios + BH-FDR/Holm), optional-stopping p-value peeking (O'Brien-Fleming & Always-Valid mSPRT), and heterogeneous treatment targeting (cross-fitted DR-Learner CATE uplift).

---

## Demo

> *Demo walkthrough video / GIF coming soon — automated SHIP/BLOCK decision banner, SRM health check, Standard vs CUPED variance reduction cards, SVG Qini uplift curves, sequential peeking audit chart, and interactive Power/MDE planner.*

---

## Core Failure Modes Solved

1. **Underpowered Experiments & High Metric Variance** — resolved with exact pooled and 5-fold cross-fitted **CUPED** variance reduction, cutting revenue variance by **58.06%** (**2.384x** effective sample size) and turning an unadjusted false-negative (`p = 0.1456`) into a high-confidence `SHIP` decision (`p = 7.78e-06`).
2. **Silent Randomization Bugs (SRM) & Unclustered Ratio Metrics** — automated Pearson $\chi^2$ **Sample Ratio Mismatch** gating (`BLOCK` on 52.5/47.5 split, `p = 9.14e-06`), **Delta-Method** clustered ratio variance for CTR and revenue-per-session, and **Benjamini-Hochberg FDR / Holm-Bonferroni** guardrail protection.
3. **Optional Stopping / P-Value Peeking** — empirical 500-run null A/A audit across 10 interim looks showing naive peeking inflates Type-I false positives from 5% to **19.20%** (**3.84x**), while exact **Lan-DeMets O'Brien-Fleming** $\alpha$-spending and **Always-Valid mSPRT** preserve error control.
4. **Targeting "Sure Things" & Irritating "Sleeping Dogs"** — held-out **Causal Uplift / CATE** benchmark proving naive propensity/outcome targeting loses **-$5,026.34** in Top-30% net profit, whereas a cross-fitted **DR-Learner (AIPW + LightGBM)** achieves **0.9849 Qini Coefficient**, **+$40,867.76** Top-30% net profit, and **99.92% Sleeping-Dog Avoidance**.

---

## System Architecture

```mermaid
flowchart LR
    SIM["Deterministic Simulator<br/>(A/B, SRM, 500x10 A/A, 15k Uplift)"] --> DDB["DuckDB Analytics Layer<br/>(Variant, Segment, 14-Day SQL)"]
    SIM --> AB["Statistical Experimentation Engine<br/>SRM • Welch/MWU • Delta Ratio • CUPED<br/>BH-FDR/Holm • OBF & mSPRT • Power"]
    SIM --> UP["Causal Uplift Workbench<br/>Random • Naive Outcome<br/>T-Learner • DR-Learner (AIPW Cross-Fit)"]
    DDB --> AB
    DDB --> UP
    AB --> API["FastAPI Service & CLI (`ab-causal-bench`)<br/>/api/readout • /api/peeking-audit<br/>/api/uplift • /api/power"]
    UP --> API
    API --> UI["Interactive Workbench UI<br/>Decision Banner • CUPED Cards<br/>SVG Qini & Peeking Charts • Power Planner"]
    AB --> EVAL["Reproducible Eval Harness<br/>eval/run_eval.py -> eval/results.json"]
    UP --> EVAL
```

---

## Verified Benchmark Results

All metrics below are reproduced deterministically (`seed=42`) by `.venv/bin/python eval/run_eval.py` and copied verbatim from [`eval/results.json`](eval/results.json).

### 1. Pricing & Onboarding A/B Readout: Standard Welch vs CUPED (N = 12,000, 14 Days)

Pre-experiment revenue shares a strong correlation ($r = 0.7617$, $\hat{\theta} = 0.9132$) with post-period revenue. Unadjusted Welch inference misses the true lift (`p = 0.1456`), while CUPED cleanly detects it and triggers an automated **`SHIP`** decision after SRM (`PASS`, `p = 0.1344`) and all three guardrails pass.

| Estimator / Metric | Control Mean | Treatment Mean | Rel Lift | SE | p-value | 80% MDE (Rel) | Var Reduction | ESS Multiplier | Significant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Revenue — Welch Unadjusted** | $63.0596 | $63.9675 | +1.44% | $0.62391 | `0.1456` | 2.77% | 0.00% | 1.000x | No |
| **Revenue — CUPED (Pooled)** | $62.6160 | $64.4234 | **+2.87%** | **$0.40404** | **`7.78e-06`** | **1.80%** | **58.06%** | **2.384x** | **Yes** |
| **Revenue — CUPED (5-Fold Cross-Fit)** | $62.6158 | $64.4235 | **+2.87%** | **$0.40404** | **`7.75e-06`** | **1.80%** | **58.06%** | **2.384x** | **Yes** |
| **CTR — Delta-Method Ratio** (`clicks/sessions`) | 0.121766 | 0.126154 | +3.60% | 0.003135 | `0.1616` | — | — | — | No |
| **Rev/Session — Delta-Method Ratio** | $16.8777 | $17.1294 | +1.49% | $0.205883 | `0.2215` | — | — | — | No |

- **CUPED Theoretical vs Empirical Variance Reduction:** Theoretical $r^2 = 58.02\%$ vs Empirical **$58.06\%$** (SE & MDE reduced by **$35.24\%$**).
- **Broken Randomization (SRM 52.5/47.5 Scenario):** Observed `52.025%` treatment (`6,243` vs `5,757` control), $\chi^2 = 19.683$, $p = 9.14 \times 10^{-6} < 0.001 \Rightarrow$ **`FAIL_SRM`** & automated **`BLOCK`**.
- **Guardrail Suite (Benjamini-Hochberg FDR & Holm-Bonferroni):**
  - Client Error Rate: `0.0102` vs `0.0113` (`BH p = 0.8245`, `Holm p = 1.0000`) — **`PASS`**
  - Mean Latency (ms): `217.65` vs `218.75` (`BH p = 0.0825`, `Holm p = 0.0825`, within 12ms margin) — **`PASS`**
  - Unsubscribe Rate: `0.0173` vs `0.0169` (`BH p = 0.8769`, `Holm p = 1.0000`) — **`PASS`**

---

### 2. Sequential Peeking Audit (500 Null A/A Experiments × 10 Interim Looks, $\alpha = 5\%$)

Monitoring an A/A experiment 10 times with a fixed $|Z| > 1.96$ threshold nearly **quadruples** the false-positive rate. Exact Lan-DeMets O'Brien-Fleming boundaries and Always-Valid mSPRT restore Type-I error control.

| Monitoring Strategy | Final-Look $\|Z\|$ Crit | Empirical Type-I Error (%) | Inflation Factor | Controls $\alpha$? |
| --- | ---: | ---: | ---: | :---: |
| **Fixed Horizon (Final Look Only)** | 1.9600 | **4.80%** | 0.96x | Yes |
| **Naive Peeking ($p < 0.05$ every look)** | 1.9600 | **19.20%** | **3.84x** | **No** |
| **Bonferroni Peeking ($\alpha / K$)** | 2.8070 | **3.00%** | 0.60x | Yes |
| **O'Brien-Fleming Alpha-Spending (Lan-DeMets)** | 2.1217 | **5.40%**\* | 1.08x | Yes |
| **Always-Valid mSPRT (Johari et al.)** | 3.0378 | **0.40%** | 0.08x | Yes |

*\*O'Brien-Fleming exact theoretical Type-I spending is `5.00%` (verified `4.9905%` on 200,000 Monte Carlo paths); `5.40%` on `N = 500` runs (`27/500`) is within 0.41 Monte Carlo SE ($\pm 0.97\%$) of nominal 5.0%.*

---

### 3. Causal Uplift / CATE Benchmark (15,000 Users, 5,250 Strictly Held-Out Test Split)

Campaign economics: **$100** net value per incremental conversion, **$4** contact cost per targeted user. Overall test ATE is near zero (`+0.71pp`) because **Persuadables** (`+32.80pp`) and **Sleeping Dogs** (`-34.43pp`) cancel out under blanket targeting.

| Targeting Model | Qini Coeff | AUUC | Top-30% Lift | Top-30% Inc. Conv. | Top-30% Net Profit | Sleeping-Dog Avoidance | Persuadable Capture | CATE RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Targeting** | +0.0523 | +0.00741 | -0.33pp | -5.2 | -$6,823.66 | 69.61% | 29.78% | — |
| **Naive Outcome / Propensity (LightGBM)** | -0.1078 | -0.00446 | +0.81pp | +12.7 | -$5,026.34 | 78.73% | 2.38% | — |
| **T-Learner (LightGBM)** | +0.9565 | +0.07483 | +29.51pp | +464.8 | +$40,181.39 | 99.85% | 98.96% | 0.0828 |
| **DR-Learner (AIPW + LightGBM Cross-Fit)** | **+0.9849** | **+0.07698** | **+29.95pp** | **+471.7** | **+$40,867.76** | **99.92%** | **97.69%** | 0.0879 |

#### Held-Out Persona CATE Recovery & Top-30% Allocation

| Persona | Test Users | True CATE | T-Learner Pred | DR-Learner Pred | Naive Pred Conv | DR Top-30% Share | Naive Top-30% Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Persuadables** | 1,343 | +32.80pp | +32.35pp | +31.98pp | 30.58% | **97.7%** | 2.4% |
| **Sure Things** | 1,270 | +0.53pp | +1.75pp | +1.58pp | 77.54% | 17.2% | **99.8%** |
| **Lost Causes** | 1,344 | +0.01pp | +0.34pp | +0.77pp | 4.90% | 3.2% | 0.0% |
| **Sleeping Dogs** | 1,293 | -34.43pp | -28.69pp | -27.61pp | 39.49% | **0.1%** | **21.3%** |

- **Sleeping-Dog Negative CATE Sign Accuracy:** **99.23%** for DR-Learner and **98.92%** for T-Learner.

---

## Mathematical Foundations

- **CUPED Variance Reduction (Deng et al., 2013):**
  $$Y_i^{\text{cuped}} = Y_i - \hat{\theta}(X_i - \bar{X}), \qquad \hat{\theta} = \frac{\widehat{\text{Cov}}(Y, X)}{\widehat{\text{Var}}(X)}, \qquad \frac{\text{Var}(Y^{\text{cuped}})}{\text{Var}(Y)} = 1 - \rho_{YX}^2$$
- **Delta-Method Ratio Metric Variance (User-Clustered):**
  $$\widehat{\text{Var}}\!\left(\frac{\bar{Y}}{\bar{X}}\right) = \frac{1}{n\,\bar{X}^2}\left(s_Y^2 - 2\hat{R}\,s_{YX} + \hat{R}^2 s_X^2\right)$$
- **Lan-DeMets O'Brien-Fleming Alpha-Spending:**
  $$\alpha^*(t) = 2\left(1 - \Phi\!\left(\frac{z_{1-\alpha/2}}{\sqrt{t}}\right)\right), \quad t \in (0, 1]$$
  Sequential critical boundaries $c_k$ are solved via recursive numerical integration of the surviving Brownian motion density $B(t_k) = \sqrt{t_k} Z_k$.
- **DR-Learner AIPW Pseudo-Outcome (Kennedy, 2023):**
  $$\psi_i = \hat{\mu}_1^{(-k)}(X_i) - \hat{\mu}_0^{(-k)}(X_i) + \frac{W_i\big(Y_i - \hat{\mu}_1^{(-k)}(X_i)\big)}{\hat{e}^{(-k)}(X_i)} - \frac{(1 - W_i)\big(Y_i - \hat{\mu}_0^{(-k)}(X_i)\big)}{1 - \hat{e}^{(-k)}(X_i)}$$
  fitted out-of-fold via stratified 5-fold cross-fitting and regressed on $X$ in Stage 2 with regularized LightGBM.

---

## Quickstart

### 1. Local Setup (`uv` + Python 3.12)

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Run CLI, Evaluation Suite & Tests

```bash
# Experiment readout with SRM, CUPED & guardrails
.venv/bin/ab-causal-bench readout --scenario pricing_onboarding
.venv/bin/ab-causal-bench readout --scenario srm_broken

# Reproduce full benchmark -> eval/results.json
.venv/bin/python eval/run_eval.py

# Lint & test suite
.venv/bin/ruff check src tests eval
.venv/bin/pytest -q
```

### 3. Launch FastAPI Service & Interactive Workbench UI

```bash
.venv/bin/ab-causal-bench serve --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/`** to use the self-contained interactive workbench (Decision Banner, SRM Badge, Standard vs CUPED cards, SVG Qini Uplift Curve, Sequential Peeking Audit chart, and live Power/MDE calculator).

#### REST Endpoints
- `GET /health` — Service health probe
- `GET /api/readout?scenario=pricing_onboarding|srm_broken|guardrail_regression` — Full A/B + SRM + CUPED + Guardrails + DuckDB SQL readout
- `GET /api/peeking-audit?n_experiments=500&n_looks=10` — Empirical null A/A peeking audit
- `GET /api/uplift?n_users=15000` — Holdout uplift model comparison, Qini curves & persona CATE breakdown
- `GET|POST /api/power` — Interactive Standard vs CUPED sample-size & MDE planner

---

## Docker

Pull the published container image directly from GitHub Container Registry:

```bash
docker pull ghcr.io/omid511/ab-causal-bench:latest
docker run --rm -p 8000:8000 ghcr.io/omid511/ab-causal-bench:latest
```

Or build locally:

```bash
docker build -t ab-causal-bench .
docker run --rm -p 8000:8000 ab-causal-bench
```

---

## Practical Production Trade-Offs

- **Pooled vs Cross-Fitted CUPED:** Pooled $\hat{\theta}$ is exact and unbiased under clean randomization for a single covariate; 5-fold cross-fitting generalizes safely to multi-covariate ML regression adjustment (CUPAC / ML-CUPED) without finite-sample variance-underestimation bias.
- **O'Brien-Fleming vs Always-Valid mSPRT:** O'Brien-Fleming requires pre-specified maximum sample size (`N_max`) and preserves almost full fixed-horizon power (`final z = 2.12` vs `1.96`), whereas mSPRT supports unlimited continuous peeking at the cost of wider boundaries (`z ≈ 3.04`) and higher sample requirements.
- **T-Learner vs DR-Learner:** T-Learner is simple and low-variance when treatment/control splits are balanced, but regularizes $\hat{\mu}_1$ and $\hat{\mu}_0$ independently (which can induce regularization bias in $\hat{\tau}$). DR-Learner orthogonalizes nuisance errors and shines especially under propensity imbalance or strong confounding; clipping $\hat{e}(x) \in [0.05, 0.95]$ prevents inverse-propensity variance blowup.
- **SRM as a Hard Ship Gate:** Any experiment with `p < 0.001` on the allocation $\chi^2$ test is automatically marked **`BLOCK`**—downstream CUPED lifts cannot rescue biased assignment or dropped telemetry.

---

## Project Layout

```text
ab-causal-bench/
├── .github/workflows/
│   ├── ci.yml             # Ruff + Pytest + eval smoke + Docker build check
│   └── cd.yml             # GHCR image publish + tag-triggered GitHub Releases
├── pyproject.toml
├── Dockerfile
├── LICENSE
├── src/ab_causal_bench/
│   ├── simulator.py       # Deterministic A/B, SRM, A/A peeking & 4-persona uplift generator + DuckDB warehouse
│   ├── ab_engine.py       # SRM, Welch/MWU, Delta ratio, CUPED, BH/Holm, exact OBF & mSPRT, Power/MDE
│   ├── uplift.py          # Random, Naive Outcome, T-Learner, Cross-Fit DR-Learner, Qini/AUUC/Sleeping-Dog metrics
│   ├── api.py             # FastAPI REST endpoints & static UI serving
│   ├── cli.py             # `ab-causal-bench` CLI (`readout`, `eval`, `serve`)
│   └── static/index.html  # Zero-build-tool interactive experimentation workbench UI
├── eval/
│   ├── run_eval.py        # Reproducible benchmark runner
│   └── results.json       # Verified deterministic metrics
└── tests/
    ├── test_simulator_duckdb.py
    ├── test_ab_engine.py
    ├── test_uplift.py
    └── test_api_and_cli.py
```
