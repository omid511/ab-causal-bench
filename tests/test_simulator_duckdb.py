"""Unit tests for synthetic experiment generation and DuckDB analytics queries."""

from __future__ import annotations

import numpy as np
import pytest

from ab_causal_bench.simulator import (
    ExperimentWarehouse,
    generate_aa_peeking_streams,
    generate_ab_experiment,
    generate_srm_experiment,
    generate_uplift_dataset,
)


def test_ab_experiment_deterministic_and_correlated() -> None:
    df1 = generate_ab_experiment(n_users=12_000, seed=42)
    df2 = generate_ab_experiment(n_users=12_000, seed=42)
    assert df1.equals(df2)
    assert len(df1) == 12_000

    corr = float(np.corrcoef(df1["revenue"], df1["pre_period_revenue"])[0, 1])
    assert 0.68 <= corr <= 0.84, f"Expected pre/post correlation around 0.70-0.80, got {corr}"

    trt_share = float((df1["variant"] == "treatment").mean())
    assert 0.485 <= trt_share <= 0.515


def test_srm_experiment_skewed_split() -> None:
    df = generate_srm_experiment(n_users=12_000, treatment_share=0.525, seed=42)
    trt_share = float((df["variant"] == "treatment").mean())
    assert 0.515 <= trt_share <= 0.535


def test_aa_peeking_streams_distribution() -> None:
    sim = generate_aa_peeking_streams(n_experiments=500, n_looks=10, seed=42)
    assert sim.z_stats.shape == (500, 10)
    assert np.allclose(sim.info_fractions, np.linspace(0.1, 1.0, 10))
    # Final look under null should be approx N(0, 1)
    assert abs(float(np.mean(sim.z_stats[:, -1]))) < 0.15
    assert 0.85 <= float(np.std(sim.z_stats[:, -1])) <= 1.15


def test_uplift_dataset_four_personas() -> None:
    df = generate_uplift_dataset(n_users=15_000, seed=42)
    assert len(df) == 15_000
    personas = set(df["persona"].unique())
    assert personas == {"Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"}

    means = df.groupby("persona")["true_cate"].mean()
    assert means["Persuadables"] > 0.22
    assert means["Sleeping Dogs"] < -0.20
    assert abs(means["Sure Things"]) < 0.03
    assert abs(means["Lost Causes"]) < 0.02


def test_duckdb_warehouse_queries() -> None:
    ab_df = generate_ab_experiment(n_users=4_000, seed=42)
    uplift_df = generate_uplift_dataset(n_users=4_000, seed=42)

    wh = ExperimentWarehouse()
    try:
        wh.register_ab_experiment(ab_df)
        wh.register_uplift_dataset(uplift_df)

        var_summary = wh.variant_summary()
        assert len(var_summary) == 2
        total_users = sum(row["users"] for row in var_summary)
        assert total_users == 4_000
        ctrl_sql = next(r for r in var_summary if r["variant"] == "control")
        expected_mean = float(ab_df[ab_df["variant"] == "control"]["revenue"].mean())
        assert ctrl_sql["mean_revenue"] == pytest.approx(expected_mean, abs=1e-3)

        seg_summary = wh.segment_summary()
        assert {r["segment"] for r in seg_summary} == {"smb", "mid_market", "enterprise"}

        daily = wh.daily_trajectory()
        assert len(daily) == 14
        assert daily[-1]["cum_control_users"] + daily[-1]["cum_treatment_users"] == 4_000

        persona_sql = wh.uplift_persona_summary()
        assert len(persona_sql) == 4
        assert persona_sql[0]["persona"] == "Persuadables"
        assert persona_sql[-1]["persona"] == "Sleeping Dogs"
    finally:
        wh.close()
