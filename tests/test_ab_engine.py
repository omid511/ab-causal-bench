"""Unit tests for SRM, Welch/MWU, Delta-Method Ratio, CUPED, Multiple Testing, Peeking & Power."""

from __future__ import annotations

import numpy as np
import pytest

from ab_causal_bench.ab_engine import (
    adjust_pvalues,
    analyze_ab_experiment,
    check_srm,
    compute_power_and_mde,
    cuped_adjustment,
    delta_method_ratio_test,
    mann_whitney_test,
    obrien_fleming_boundaries,
    run_peeking_audit,
    welch_ttest,
)
from ab_causal_bench.simulator import (
    generate_aa_peeking_streams,
    generate_ab_experiment,
    generate_srm_experiment,
)


def test_srm_passes_balanced_and_blocks_broken_split() -> None:
    balanced = check_srm(n_control=5985, n_treatment=6015, expected_treatment_share=0.50)
    assert balanced["srm_detected"] is False
    assert balanced["status"] == "PASS"

    broken = check_srm(n_control=5700, n_treatment=6300, expected_treatment_share=0.50)
    assert broken["srm_detected"] is True
    assert broken["status"] == "FAIL_SRM"
    assert broken["p_value"] < 1e-6

    df_srm = generate_srm_experiment(n_users=12_000, treatment_share=0.525, seed=42)
    readout = analyze_ab_experiment(df_srm)
    assert readout["srm"]["srm_detected"] is True
    assert readout["decision"] == "BLOCK"


def test_cuped_exact_variance_reduction_identity() -> None:
    """Verify exact CUPED mathematical identities: VR = r^2, SE_red = 1 - sqrt(1-r^2), ESS = 1/(1-r^2)."""
    rng = np.random.default_rng(123)
    n = 10_000
    r_target = 0.80
    xc = rng.normal(50.0, 10.0, n)
    xt = rng.normal(50.0, 10.0, n)
    yc = 50.0 + r_target * (xc - 50.0) + np.sqrt(1.0 - r_target**2) * rng.normal(0.0, 10.0, n)
    yt = 50.5 + r_target * (xt - 50.0) + np.sqrt(1.0 - r_target**2) * rng.normal(0.0, 10.0, n)

    pooled = cuped_adjustment(yc, yt, xc, xt, mode="pooled")
    cross_fit = cuped_adjustment(yc, yt, xc, xt, mode="cross_fit", seed=123)

    r_obs = pooled["correlation_r"]
    expected_vr_pct = (r_obs**2) * 100.0
    expected_se_red_pct = (1.0 - np.sqrt(1.0 - r_obs**2)) * 100.0
    expected_ess = 1.0 / (1.0 - r_obs**2)

    assert pooled["empirical_var_reduction_pct"] == pytest.approx(expected_vr_pct, abs=0.4)
    assert pooled["se_reduction_pct"] == pytest.approx(expected_se_red_pct, abs=0.4)
    assert pooled["mde_reduction_pct"] == pytest.approx(pooled["se_reduction_pct"], abs=1e-6)
    assert pooled["effective_sample_size_multiplier"] == pytest.approx(expected_ess, rel=0.02)
    # Cross-fit should match pooled very closely at large N
    assert cross_fit["empirical_var_reduction_pct"] == pytest.approx(
        pooled["empirical_var_reduction_pct"], abs=0.5
    )


def test_welch_and_mann_whitney_detect_lift() -> None:
    rng = np.random.default_rng(7)
    yc = rng.normal(100.0, 15.0, 2_000)
    yt = rng.normal(103.5, 15.0, 2_000)

    w_res = welch_ttest(yc, yt)
    m_res = mann_whitney_test(yc, yt)
    assert w_res["significant"] is True
    assert w_res["abs_lift"] > 2.0
    assert m_res["significant"] is True
    assert m_res["prob_superiority"] > 0.54


def test_delta_method_ratio_metric_clustered_variance() -> None:
    """When sessions within a user share strong correlation, Delta-method SE exceeds naive binomial SE."""
    rng = np.random.default_rng(99)
    n_users = 3_000
    # Each user has 10 sessions; clicks are heavily clustered by user-level latent CTR
    sessions_c = np.full(n_users, 10, dtype=np.int64)
    sessions_t = np.full(n_users, 10, dtype=np.int64)
    p_user_c = rng.beta(0.8, 3.2, size=n_users)
    p_user_t = rng.beta(0.85, 3.15, size=n_users)
    clicks_c = rng.binomial(sessions_c, p_user_c)
    clicks_t = rng.binomial(sessions_t, p_user_t)

    res = delta_method_ratio_test(clicks_c, sessions_c, clicks_t, sessions_t)
    assert res["se_naive_unclustered"] is not None
    # Strong within-user clustering inflates true Delta-method SE well above naive unclustered SE
    assert res["se_delta"] > 1.5 * res["se_naive_unclustered"]


def test_multiple_testing_bh_and_holm() -> None:
    raw = [0.004, 0.03, 0.045, 0.40]
    bh = adjust_pvalues(raw, method="bh", alpha=0.05)
    holm = adjust_pvalues(raw, method="holm", alpha=0.05)

    for p_raw, p_bh, p_holm in zip(raw, bh["adjusted_p_values"], holm["adjusted_p_values"], strict=True):
        assert p_raw <= p_bh + 1e-12
        assert p_bh <= p_holm + 1e-12
    assert bh["rejected"][0] is True
    assert holm["rejected"][0] is True
    assert bh["rejected"][-1] is False


def test_obrien_fleming_boundaries_monotone_and_exact() -> None:
    fracs = np.linspace(0.1, 1.0, 10)
    obf = obrien_fleming_boundaries(fracs, alpha=0.05)
    z = obf["z_boundaries"]
    assert len(z) == 10
    # Boundaries must decrease monotonically across looks
    assert all(z[i] > z[i + 1] for i in range(len(z) - 1))
    # Exact Lan-DeMets OBF final boundary for K=10 at alpha=0.05 is ~2.1217
    assert 2.00 <= z[-1] <= 2.18
    assert obf["cumulative_alpha_spent"][-1] == pytest.approx(0.05, abs=1e-6)


def test_peeking_audit_inflation_and_control() -> None:
    sim = generate_aa_peeking_streams(n_experiments=500, n_looks=10, seed=42)
    audit = run_peeking_audit(sim, alpha=0.05)

    by_name = {s["strategy"]: s for s in audit["strategies"]}
    # Naive peeking inflates Type-I error dramatically (~17-22%)
    assert by_name["naive_peeking"]["empirical_type1_error_pct"] >= 14.0
    assert by_name["naive_peeking"]["controls_alpha"] is False

    # O'Brien-Fleming, Bonferroni, and mSPRT control Type-I error near/below 5%
    assert by_name["obrien_fleming_spending"]["empirical_type1_error_pct"] <= 6.5
    assert by_name["bonferroni_peeking"]["empirical_type1_error_pct"] <= 6.0
    assert by_name["always_valid_msprt"]["empirical_type1_error_pct"] <= 6.0


def test_power_calculator_and_guardrail_regression_block() -> None:
    pw = compute_power_and_mde(
        baseline_mean=60.0,
        baseline_std=40.0,
        mde_relative_pct=3.0,
        cuped_r=0.80,
        daily_users_total=2_000,
        fixed_n_per_arm=6_000,
    )
    assert pw["cuped"]["variance_reduction_pct"] == pytest.approx(64.0, abs=0.01)
    assert pw["cuped"]["sample_savings_pct"] == pytest.approx(64.0, abs=0.5)
    assert pw["cuped"]["n_per_arm"] < pw["standard"]["n_per_arm"]
    assert pw["fixed_sample_mde"]["cuped_mde_rel_pct"] < pw["fixed_sample_mde"]["standard_mde_rel_pct"]

    df_reg = generate_ab_experiment(n_users=12_000, seed=42, scenario="guardrail_regression")
    readout = analyze_ab_experiment(df_reg)
    assert readout["srm"]["srm_detected"] is False
    assert readout["decision"] == "BLOCK"
    assert any(g["status"] == "FAIL" for g in readout["guardrails"])
