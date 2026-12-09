"""FastAPI service for AB Causal Bench workbench."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ab_causal_bench import __version__
from ab_causal_bench.ab_engine import (
    analyze_ab_experiment,
    compute_power_and_mde,
    run_peeking_audit,
)
from ab_causal_bench.simulator import (
    generate_aa_peeking_streams,
    generate_ab_experiment,
    generate_srm_experiment,
    generate_uplift_dataset,
)
from ab_causal_bench.uplift import run_uplift_benchmark

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="AB Causal Bench — A/B Testing, CUPED & Uplift Workbench",
    description="Production A/B Testing, CUPED Variance Reduction, Sequential Peeking Audit & Causal Uplift Workbench",
    version=__version__,
)


class PowerRequest(BaseModel):
    baseline_mean: float = Field(default=62.0, gt=0)
    baseline_std: float = Field(default=44.0, gt=0)
    mde_relative_pct: float = Field(default=3.0, gt=0)
    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    power: float = Field(default=0.80, ge=0.5, lt=0.999)
    cuped_r: float = Field(default=0.76, gt=-0.99, lt=0.99)
    daily_users_total: int = Field(default=2_000, ge=10)
    fixed_n_per_arm: int | None = Field(default=6_000, ge=10)


@lru_cache(maxsize=16)
def _cached_readout(scenario: str, n_users: int, seed: int) -> dict[str, Any]:
    if scenario == "pricing_onboarding":
        df = generate_ab_experiment(n_users=n_users, seed=seed, scenario="pricing_onboarding")
        return analyze_ab_experiment(df, experiment_name="Pricing & Onboarding Redesign")
    if scenario == "srm_broken":
        df = generate_srm_experiment(n_users=n_users, treatment_share=0.525, seed=seed)
        return analyze_ab_experiment(df, experiment_name="Broken Randomization (SRM 52.5/47.5)")
    if scenario == "guardrail_regression":
        df = generate_ab_experiment(n_users=n_users, seed=seed, scenario="guardrail_regression")
        return analyze_ab_experiment(df, experiment_name="Checkout Flow (Guardrail Regression)")
    raise ValueError(f"Unknown scenario: {scenario}")


@lru_cache(maxsize=8)
def _cached_peeking(n_experiments: int, n_looks: int, alpha: float, seed: int) -> dict[str, Any]:
    sim = generate_aa_peeking_streams(n_experiments=n_experiments, n_looks=n_looks, seed=seed)
    return run_peeking_audit(sim, alpha=alpha)


@lru_cache(maxsize=4)
def _cached_uplift(n_users: int, seed: int) -> dict[str, Any]:
    df = generate_uplift_dataset(n_users=n_users, seed=seed)
    return run_uplift_benchmark(df, seed=seed)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the self-contained interactive AB Causal Bench workbench UI."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Workbench UI asset missing.")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe endpoint."""
    return {
        "status": "ok",
        "service": "ab-causal-bench",
        "version": __version__,
    }


@app.get("/api/readout")
def get_readout(
    scenario: Literal["pricing_onboarding", "srm_broken", "guardrail_regression"] = Query(
        default="pricing_onboarding"
    ),
    n_users: int = Query(default=12_000, ge=500, le=50_000),
    seed: int = Query(default=42),
) -> dict[str, Any]:
    """Return full A/B readout including SRM check, CUPED, ratio metrics, guardrails, and decision card."""
    return _cached_readout(scenario=scenario, n_users=n_users, seed=seed)


@app.get("/api/peeking-audit")
def get_peeking_audit(
    n_experiments: int = Query(default=500, ge=50, le=2_000),
    n_looks: int = Query(default=10, ge=2, le=20),
    alpha: float = Query(default=0.05, gt=0.001, lt=0.25),
    seed: int = Query(default=42),
) -> dict[str, Any]:
    """Return empirical A/A sequential peeking false-positive comparison."""
    return _cached_peeking(n_experiments=n_experiments, n_looks=n_looks, alpha=alpha, seed=seed)


@app.get("/api/uplift")
def get_uplift(
    n_users: int = Query(default=15_000, ge=2_000, le=30_000),
    seed: int = Query(default=42),
) -> dict[str, Any]:
    """Return causal uplift Qini curves, model benchmarks, and persona CATE breakdown."""
    return _cached_uplift(n_users=n_users, seed=seed)


@app.get("/api/power")
def get_power(
    baseline_mean: float = Query(default=62.0, gt=0),
    baseline_std: float = Query(default=44.0, gt=0),
    mde_relative_pct: float = Query(default=3.0, gt=0),
    alpha: float = Query(default=0.05, gt=0, lt=0.5),
    power: float = Query(default=0.80, ge=0.5, lt=0.999),
    cuped_r: float = Query(default=0.76, gt=-0.99, lt=0.99),
    daily_users_total: int = Query(default=2_000, ge=10),
    fixed_n_per_arm: int | None = Query(default=6_000, ge=10),
) -> dict[str, Any]:
    """Interactive Power & MDE calculator comparing Standard vs CUPED designs."""
    return compute_power_and_mde(
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
        mde_relative_pct=mde_relative_pct,
        alpha=alpha,
        power=power,
        cuped_r=cuped_r,
        daily_users_total=daily_users_total,
        fixed_n_per_arm=fixed_n_per_arm,
    )


@app.post("/api/power")
def post_power(req: PowerRequest) -> dict[str, Any]:
    """POST interface for the interactive Power & MDE calculator."""
    return compute_power_and_mde(
        baseline_mean=req.baseline_mean,
        baseline_std=req.baseline_std,
        mde_relative_pct=req.mde_relative_pct,
        alpha=req.alpha,
        power=req.power,
        cuped_r=req.cuped_r,
        daily_users_total=req.daily_users_total,
        fixed_n_per_arm=req.fixed_n_per_arm,
    )
