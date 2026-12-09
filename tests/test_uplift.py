"""Unit tests for Causal Uplift / CATE modeling (T-Learner, DR-Learner, Qini, Sleeping Dogs)."""

from __future__ import annotations

import numpy as np
import pytest

from ab_causal_bench.simulator import generate_uplift_dataset
from ab_causal_bench.uplift import compute_qini_curve, run_uplift_benchmark


@pytest.fixture(scope="module")
def uplift_results() -> dict:
    df = generate_uplift_dataset(n_users=8_000, seed=42)
    return run_uplift_benchmark(df, test_size=0.35, seed=42)


def test_t_learner_and_dr_learner_beat_random_and_naive_on_qini_and_auuc(uplift_results: dict) -> None:
    models = {m["model"]: m for m in uplift_results["models"]}

    for learner in ("t_learner", "dr_learner"):
        assert models[learner]["qini_coefficient"] > 0.60
        assert models[learner]["qini_coefficient"] > models["random"]["qini_coefficient"] + 0.50
        assert models[learner]["qini_coefficient"] > models["naive_outcome"]["qini_coefficient"] + 0.60
        assert models[learner]["auuc"] > models["random"]["auuc"] + 0.03
        assert models[learner]["auuc"] > models["naive_outcome"]["auuc"] + 0.04
        assert models[learner]["top30_incremental_lift_pp"] > 18.0
        assert models[learner]["top30_incremental_net_profit_usd"] > 10_000.0


def test_naive_outcome_fails_on_sleeping_dogs_and_sure_things(uplift_results: dict) -> None:
    models = {m["model"]: m for m in uplift_results["models"]}
    # Naive outcome ranks Sure Things + Sleeping Dogs highest -> negative or terrible top-30% lift
    assert models["naive_outcome"]["top30_incremental_lift_pp"] < 0.0
    assert models["naive_outcome"]["top30_incremental_net_profit_usd"] < 0.0
    assert models["naive_outcome"]["sleeping_dog_avoidance_pct"] < models["dr_learner"]["sleeping_dog_avoidance_pct"]


def test_sleeping_dog_negative_cate_recovery(uplift_results: dict) -> None:
    models = {m["model"]: m for m in uplift_results["models"]}
    personas = {p["persona"]: p for p in uplift_results["persona_breakdown"]}
    dogs = personas["Sleeping Dogs"]

    assert dogs["true_cate_pp"] < -20.0
    assert dogs["dr_learner_pred_cate_pp"] < -15.0
    assert dogs["t_learner_pred_cate_pp"] < -15.0
    assert models["dr_learner"]["sleeping_dog_avoidance_pct"] >= 95.0
    assert models["t_learner"]["sleeping_dog_avoidance_pct"] >= 95.0
    assert models["dr_learner"]["sleeping_dog_negative_cate_pct"] >= 85.0


def test_persuadables_positive_cate_recovery(uplift_results: dict) -> None:
    personas = {p["persona"]: p for p in uplift_results["persona_breakdown"]}
    pers = personas["Persuadables"]

    assert pers["true_cate_pp"] > 22.0
    assert pers["dr_learner_pred_cate_pp"] > 18.0
    assert pers["t_learner_pred_cate_pp"] > 18.0
    assert pers["targeted_in_top30_dr_pct"] > 80.0
    assert pers["targeted_in_top30_naive_pct"] < 15.0


def test_qini_curve_properties() -> None:
    rng = np.random.default_rng(11)
    n = 2_000
    w = (rng.random(n) < 0.5).astype(np.int64)
    tau = np.where(np.arange(n) < n // 2, 0.30, -0.20)
    y = (rng.random(n) < np.clip(0.35 + w * tau, 0.01, 0.99)).astype(np.int64)

    oracle = compute_qini_curve(y, w, tau, n_points=11)
    rand = compute_qini_curve(y, w, rng.random(n), n_points=11)

    assert oracle["curve_points"][0]["fraction"] == 0.0
    assert oracle["curve_points"][0]["qini_incremental_conversions"] == 0.0
    assert oracle["curve_points"][-1]["fraction"] == 1.0
    assert oracle["qini_above_random"] > rand["qini_above_random"] + 40.0
