"""Statistical experimentation engine: SRM, Welch/MWU, Delta-Method Ratio, CUPED,
Multiple Testing, Exact Lan-DeMets O'Brien-Fleming Sequential Boundaries, mSPRT,
and Power/MDE Planning.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests

from ab_causal_bench.simulator import ExperimentWarehouse, PeekingSimulationData


def check_srm(
    n_control: int,
    n_treatment: int,
    expected_treatment_share: float = 0.50,
    alpha: float = 0.001,
) -> dict[str, Any]:
    """Run Pearson chi-square goodness-of-fit test for Sample Ratio Mismatch (SRM).

    Default alpha=0.001 follows industry experimentation platform best practices
    (Kohavi et al., Microsoft ExP) to avoid false alarms while reliably catching
    assignment/logging bugs.
    """
    total = int(n_control + n_treatment)
    if total <= 0:
        raise ValueError("Total sample size must be positive for SRM check.")

    exp_treatment = total * expected_treatment_share
    exp_control = total * (1.0 - expected_treatment_share)
    chi2_stat, p_value = stats.chisquare(
        f_obs=np.array([n_control, n_treatment], dtype=np.float64),
        f_exp=np.array([exp_control, exp_treatment], dtype=np.float64),
    )

    observed_share = n_treatment / total
    srm_detected = bool(p_value < alpha)

    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "total_users": total,
        "observed_treatment_share": round(float(observed_share), 6),
        "expected_treatment_share": round(float(expected_treatment_share), 6),
        "share_diff_pp": round(float((observed_share - expected_treatment_share) * 100.0), 4),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "srm_detected": srm_detected,
        "status": "FAIL_SRM" if srm_detected else "PASS",
    }


def welch_ttest(
    y_control: np.ndarray,
    y_treatment: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two-sample Welch t-test with exact Welch-Satterthwaite degrees of freedom."""
    yc = np.asarray(y_control, dtype=np.float64)
    yt = np.asarray(y_treatment, dtype=np.float64)
    nc, nt = len(yc), len(yt)
    if nc < 2 or nt < 2:
        raise ValueError("Each variant must contain at least 2 observations.")

    mean_c = float(np.mean(yc))
    mean_t = float(np.mean(yt))
    var_c = float(np.var(yc, ddof=1))
    var_t = float(np.var(yt, ddof=1))

    diff = mean_t - mean_c
    se = float(np.sqrt(var_c / nc + var_t / nt))
    if se == 0.0:
        t_stat = 0.0
        p_value = 1.0
        df = float(nc + nt - 2)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    else:
        t_stat = diff / se
        num = (var_c / nc + var_t / nt) ** 2
        den = ((var_c / nc) ** 2) / (nc - 1) + ((var_t / nt) ** 2) / (nt - 1)
        df = float(num / den)
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))

    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se
    rel_lift_pct = (diff / mean_c * 100.0) if mean_c != 0.0 else 0.0
    z_mde = float(stats.norm.ppf(1.0 - alpha / 2.0) + stats.norm.ppf(0.80))
    mde_abs = z_mde * se
    mde_rel_pct = (mde_abs / abs(mean_c) * 100.0) if mean_c != 0.0 else 0.0

    return {
        "control_mean": round(mean_c, 4),
        "treatment_mean": round(mean_t, 4),
        "control_std": round(float(np.sqrt(var_c)), 4),
        "treatment_std": round(float(np.sqrt(var_t)), 4),
        "abs_lift": round(diff, 4),
        "rel_lift_pct": round(rel_lift_pct, 4),
        "se": round(se, 5),
        "t_stat": round(t_stat, 4),
        "df": round(df, 2),
        "p_value": float(p_value),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "mde_80_abs": round(mde_abs, 4),
        "mde_80_rel_pct": round(mde_rel_pct, 4),
        "significant": bool(p_value < alpha),
    }


def mann_whitney_test(
    y_control: np.ndarray,
    y_treatment: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Non-parametric two-sided Mann-Whitney U test with rank-biserial correlation."""
    yc = np.asarray(y_control, dtype=np.float64)
    yt = np.asarray(y_treatment, dtype=np.float64)
    res = stats.mannwhitneyu(yt, yc, alternative="two-sided")
    u_stat = float(res.statistic)
    p_value = float(res.pvalue)
    # Probability of superiority P(Y_T > Y_C) + 0.5 P(Y_T == Y_C)
    prob_superiority = u_stat / (len(yc) * len(yt))
    rank_biserial = 2.0 * prob_superiority - 1.0
    return {
        "u_stat": round(u_stat, 2),
        "p_value": p_value,
        "prob_superiority": round(prob_superiority, 4),
        "rank_biserial": round(rank_biserial, 4),
        "significant": bool(p_value < alpha),
    }


def delta_method_ratio_test(
    num_control: np.ndarray,
    den_control: np.ndarray,
    num_treatment: np.ndarray,
    den_treatment: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Delta-method inference for ratio metrics (e.g., CTR = clicks/sessions, rev/session).

    Accounts for user-level clustering by computing the asymptotic variance of
    R_hat = mean(Y) / mean(X) across independent randomization units (users):
        Var(R_hat) = (s_Y^2 - 2*R_hat*s_YX + R_hat^2 * s_X^2) / (n * X_bar^2)
    """
    yc = np.asarray(num_control, dtype=np.float64)
    xc = np.asarray(den_control, dtype=np.float64)
    yt = np.asarray(num_treatment, dtype=np.float64)
    xt = np.asarray(den_treatment, dtype=np.float64)

    def _arm_ratio_var(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
        n = len(y)
        mean_y = float(np.mean(y))
        mean_x = float(np.mean(x))
        if mean_x <= 0.0:
            raise ValueError("Denominator mean must be strictly positive for ratio metrics.")
        ratio = mean_y / mean_x
        cov = np.cov(y, x, ddof=1)
        var_y = float(cov[0, 0])
        var_x = float(cov[1, 1])
        cov_yx = float(cov[0, 1])
        var_ratio = (var_y - 2.0 * ratio * cov_yx + (ratio**2) * var_x) / (n * (mean_x**2))
        return ratio, max(var_ratio, 0.0)

    r_c, var_c = _arm_ratio_var(yc, xc)
    r_t, var_t = _arm_ratio_var(yt, xt)

    diff = r_t - r_c
    se_delta = float(np.sqrt(var_c + var_t))
    z_stat = diff / se_delta if se_delta > 0 else 0.0
    p_value = float(2.0 * stats.norm.sf(abs(z_stat)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    # Naive unclustered binomial SE (for binary numerator/denominator like clicks/sessions)
    # Useful to quantify clustering inflation factor
    n_den_c = float(np.sum(xc))
    n_den_t = float(np.sum(xt))
    naive_se = None
    if 0.0 <= r_c <= 1.0 and 0.0 <= r_t <= 1.0 and n_den_c > 0 and n_den_t > 0:
        naive_se = float(np.sqrt(r_c * (1.0 - r_c) / n_den_c + r_t * (1.0 - r_t) / n_den_t))

    return {
        "control_ratio": round(r_c, 6),
        "treatment_ratio": round(r_t, 6),
        "abs_lift": round(diff, 6),
        "rel_lift_pct": round((diff / r_c * 100.0) if r_c != 0 else 0.0, 4),
        "se_delta": round(se_delta, 6),
        "se_naive_unclustered": round(naive_se, 6) if naive_se is not None else None,
        "z_stat": round(z_stat, 4),
        "p_value": p_value,
        "ci_low": round(diff - z_crit * se_delta, 6),
        "ci_high": round(diff + z_crit * se_delta, 6),
        "significant": bool(p_value < alpha),
    }


def cuped_adjustment(
    y_control: np.ndarray,
    y_treatment: np.ndarray,
    x_control: np.ndarray,
    x_treatment: np.ndarray,
    alpha: float = 0.05,
    mode: str = "pooled",
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction.

    Computes Y_cuped = Y - theta * (X - mean(X_pooled)) where:
        theta = Cov(Y, X) / Var(X)

    Supports:
      - mode="pooled": Exact Deng et al. (2013) pooled theta estimation across both arms.
      - mode="cross_fit": Out-of-fold K-fold theta estimation preventing finite-sample overfitting.

    Returns both unadjusted and CUPED-adjusted inference along with exact variance reduction %,
    standard error reduction %, effective sample size multiplier, and MDE reduction %.
    """
    yc = np.asarray(y_control, dtype=np.float64)
    yt = np.asarray(y_treatment, dtype=np.float64)
    xc = np.asarray(x_control, dtype=np.float64)
    xt = np.asarray(x_treatment, dtype=np.float64)

    if len(yc) != len(xc) or len(yt) != len(xt):
        raise ValueError("Outcome and covariate arrays must have matching lengths per arm.")

    y_all = np.concatenate([yc, yt])
    x_all = np.concatenate([xc, xt])
    n_c = len(yc)

    var_x = float(np.var(x_all, ddof=1))
    if var_x <= 1e-12:
        raise ValueError("Pre-experiment covariate has near-zero variance.")

    cov_yx = float(np.cov(y_all, x_all, ddof=1)[0, 1])
    corr_r = float(np.corrcoef(y_all, x_all)[0, 1])
    x_mean = float(np.mean(x_all))

    if mode == "pooled":
        theta = cov_yx / var_x
        y_cuped_c = yc - theta * (xc - x_mean)
        y_cuped_t = yt - theta * (xt - x_mean)
    elif mode == "cross_fit":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        y_cuped_all = np.empty_like(y_all)
        thetas: list[float] = []
        for train_idx, val_idx in kf.split(y_all):
            x_tr = x_all[train_idx]
            y_tr = y_all[train_idx]
            vx = float(np.var(x_tr, ddof=1))
            th = float(np.cov(y_tr, x_tr, ddof=1)[0, 1] / vx) if vx > 1e-12 else 0.0
            thetas.append(th)
            y_cuped_all[val_idx] = y_all[val_idx] - th * (x_all[val_idx] - float(np.mean(x_tr)))
        theta = float(np.mean(thetas))
        y_cuped_c = y_cuped_all[:n_c]
        y_cuped_t = y_cuped_all[n_c:]
    else:
        raise ValueError(f"Unsupported CUPED mode: {mode}. Use 'pooled' or 'cross_fit'.")

    raw_res = welch_ttest(yc, yt, alpha=alpha)
    cuped_res = welch_ttest(y_cuped_c, y_cuped_t, alpha=alpha)

    raw_se = float(raw_res["se"])
    cuped_se = float(cuped_res["se"])
    empirical_var_reduction = 1.0 - (cuped_se**2) / (raw_se**2) if raw_se > 0 else 0.0
    se_reduction = 1.0 - (cuped_se / raw_se) if raw_se > 0 else 0.0
    ess_multiplier = (raw_se**2) / (cuped_se**2) if cuped_se > 0 else 1.0

    # Relative lift uses the original control baseline mean so business interpretation is invariant
    raw_ctrl_mean = float(np.mean(yc))
    cuped_rel_lift_pct = (
        (float(cuped_res["abs_lift"]) / raw_ctrl_mean * 100.0) if raw_ctrl_mean != 0 else 0.0
    )
    cuped_res["rel_lift_pct"] = round(cuped_rel_lift_pct, 4)
    cuped_res["mde_80_rel_pct"] = round(
        (float(cuped_res["mde_80_abs"]) / abs(raw_ctrl_mean) * 100.0) if raw_ctrl_mean != 0 else 0.0,
        4,
    )

    return {
        "mode": mode,
        "theta": round(float(theta), 6),
        "correlation_r": round(corr_r, 4),
        "theoretical_var_reduction_pct": round(float((corr_r**2) * 100.0), 2),
        "empirical_var_reduction_pct": round(float(empirical_var_reduction * 100.0), 2),
        "se_reduction_pct": round(float(se_reduction * 100.0), 2),
        "mde_reduction_pct": round(float(se_reduction * 100.0), 2),
        "effective_sample_size_multiplier": round(float(ess_multiplier), 3),
        "unadjusted": raw_res,
        "adjusted": cuped_res,
    }


def adjust_pvalues(
    p_values: list[float],
    method: str = "bh",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Multiple-testing p-value adjustment (Benjamini-Hochberg FDR or Holm-Bonferroni)."""
    method_map = {
        "bh": "fdr_bh",
        "fdr_bh": "fdr_bh",
        "holm": "holm",
        "bonferroni": "bonferroni",
    }
    if method not in method_map:
        raise ValueError(f"Unsupported multiple-testing method: {method}")

    if not p_values:
        return {"method": method, "alpha": alpha, "adjusted_p_values": [], "rejected": []}

    rejected, pvals_adj, _, _ = multipletests(p_values, alpha=alpha, method=method_map[method])
    return {
        "method": method,
        "alpha": alpha,
        "adjusted_p_values": [float(p) for p in pvals_adj],
        "rejected": [bool(r) for r in rejected],
    }


def obrien_fleming_boundaries(
    info_fractions: np.ndarray | list[float],
    alpha: float = 0.05,
    grid_points: int = 801,
) -> dict[str, Any]:
    """Compute exact two-sided Lan-DeMets O'Brien-Fleming sequential z-boundaries.

    Uses the Lan-DeMets (1983) O'Brien-Fleming alpha-spending function:
        alpha*(t) = 2 * (1 - Phi(z_{1 - alpha/2} / sqrt(t)))
    and solves for exact sequential critical boundaries c_k via recursive numerical
    integration of the canonical Brownian motion B(t_k) = sqrt(t_k) * Z_k.
    """
    t = np.asarray(info_fractions, dtype=np.float64)
    if np.any(t <= 0.0) or np.any(t > 1.0) or not np.all(np.diff(t) > 0):
        raise ValueError("info_fractions must be strictly increasing in (0, 1].")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    cum_alpha = 2.0 * (1.0 - stats.norm.cdf(z_alpha / np.sqrt(t)))
    cum_alpha[-1] = alpha  # ensure exact total alpha spent at t=1.0
    inc_alpha = np.diff(np.concatenate([[0.0], cum_alpha]))

    z_bounds = np.empty(len(t), dtype=np.float64)

    # First look is an exact normal quantile
    z_bounds[0] = float(stats.norm.ppf(1.0 - inc_alpha[0] / 2.0)) if inc_alpha[0] > 1e-15 else 8.0

    # Maintain surviving density of B(t_{k-1}) on [-b_{k-1}, b_{k-1}] where b_k = c_k * sqrt(t_k)
    b_prev = z_bounds[0] * np.sqrt(t[0])
    x_prev = np.linspace(-b_prev, b_prev, grid_points)
    dx_prev = x_prev[1] - x_prev[0]
    w_prev = np.ones(grid_points) * dx_prev
    w_prev[0] *= 0.5
    w_prev[-1] *= 0.5
    f_prev = stats.norm.pdf(x_prev, loc=0.0, scale=np.sqrt(t[0]))

    for k in range(1, len(t)):
        target_exit = float(inc_alpha[k])
        dt = float(t[k] - t[k - 1])
        sd_inc = np.sqrt(dt)
        sqrt_tk = np.sqrt(t[k])

        if target_exit <= 1e-15:
            c_k = 8.0
        else:
            lo, hi = 0.5, 10.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                b_val = mid * sqrt_tk
                p_upper = stats.norm.sf((b_val - x_prev) / sd_inc)
                p_lower = stats.norm.cdf((-b_val - x_prev) / sd_inc)
                exit_prob = float(np.sum(w_prev * f_prev * (p_upper + p_lower)))
                if exit_prob > target_exit:
                    lo = mid
                else:
                    hi = mid
            c_k = 0.5 * (lo + hi)

        z_bounds[k] = c_k

        # Propagate surviving density to look k for next iteration
        if k < len(t) - 1:
            b_curr = c_k * sqrt_tk
            x_curr = np.linspace(-b_curr, b_curr, grid_points)
            dx_curr = x_curr[1] - x_curr[0]
            w_curr = np.ones(grid_points) * dx_curr
            w_curr[0] *= 0.5
            w_curr[-1] *= 0.5
            # Transition kernel: f_curr(y) = integral f_prev(x) * phi((y-x)/sd_inc) / sd_inc dx
            diff_mat = (x_curr[:, None] - x_prev[None, :]) / sd_inc
            kernel = stats.norm.pdf(diff_mat) / sd_inc
            f_curr = kernel @ (w_prev * f_prev)
            x_prev, w_prev, f_prev = x_curr, w_curr, f_curr

    return {
        "alpha": float(alpha),
        "info_fractions": [round(float(v), 4) for v in t],
        "cumulative_alpha_spent": [round(float(v), 6) for v in cum_alpha],
        "incremental_alpha": [round(float(v), 6) for v in inc_alpha],
        "z_boundaries": [round(float(v), 4) for v in z_bounds],
        "p_boundaries": [float(2.0 * stats.norm.sf(v)) for v in z_bounds],
    }


def msprt_z_boundaries(
    n_per_arm_at_looks: np.ndarray | list[int],
    alpha: float = 0.05,
    tau_sq: float = 0.01,
    sigma_sq: float = 1.0,
) -> np.ndarray:
    """Always-valid Mixture SPRT (Johari et al. 2017) critical z-boundaries.

    Rejects H0 when mixture likelihood ratio Lambda_n >= 1/alpha, guaranteeing
    P(exists n >= 1: |Z_n| >= c_n) <= alpha under arbitrary continuous peeking.
    """
    n_arr = np.asarray(n_per_arm_at_looks, dtype=np.float64)
    v = 2.0 * sigma_sq
    ratio = (v + n_arr * tau_sq) / (n_arr * tau_sq)
    log_term = np.log((v + n_arr * tau_sq) / (v * (alpha**2)))
    return np.sqrt(ratio * log_term)


def run_peeking_audit(
    sim_data: PeekingSimulationData,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Empirically audit Type-I false positive inflation under sequential peeking.

    Compares 5 strategies across all simulated null A/A experiments:
      1. Fixed Horizon (Final Look Only)
      2. Naive Peeking (unadjusted p < 0.05 at any look)
      3. Bonferroni Peeking (p < 0.05 / K at any look)
      4. O'Brien-Fleming Alpha-Spending (Lan-DeMets exact sequential boundaries)
      5. Always-Valid mSPRT (Johari et al. mixture sequential probability ratio test)
    """
    z = np.abs(sim_data.z_stats)
    n_exp, n_looks = z.shape
    z_fixed = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_bonf = float(stats.norm.ppf(1.0 - alpha / (2.0 * n_looks)))

    obf = obrien_fleming_boundaries(sim_data.info_fractions, alpha=alpha)
    z_obf = np.asarray(obf["z_boundaries"], dtype=np.float64)

    n_at_looks = np.round(sim_data.info_fractions * sim_data.n_per_arm_total).astype(np.int64)
    z_msprt = msprt_z_boundaries(n_at_looks, alpha=alpha, tau_sq=0.01, sigma_sq=1.0)

    def _eval_strategy(crossed_matrix: np.ndarray) -> tuple[float, list[float]]:
        cum_crossed = np.maximum.accumulate(crossed_matrix, axis=1)
        by_look = [round(float(np.mean(cum_crossed[:, k]) * 100.0), 2) for k in range(n_looks)]
        return by_look[-1], by_look

    fixed_final_fp = round(float(np.mean(z[:, -1] >= z_fixed) * 100.0), 2)
    naive_fp, naive_curve = _eval_strategy(z >= z_fixed)
    bonf_fp, bonf_curve = _eval_strategy(z >= z_bonf)
    obf_fp, obf_curve = _eval_strategy(z >= z_obf[None, :])
    msprt_fp, msprt_curve = _eval_strategy(z >= z_msprt[None, :])

    strategies = [
        {
            "strategy": "fixed_horizon_final_only",
            "label": "Fixed Horizon (Final Look Only)",
            "final_look_z_threshold": round(z_fixed, 4),
            "empirical_type1_error_pct": fixed_final_fp,
            "controls_alpha": bool(fixed_final_fp <= 6.5),
            "inflation_factor": round(fixed_final_fp / (alpha * 100.0), 2),
        },
        {
            "strategy": "naive_peeking",
            "label": "Naive Peeking (p < 0.05 every look)",
            "final_look_z_threshold": round(z_fixed, 4),
            "empirical_type1_error_pct": naive_fp,
            "controls_alpha": bool(naive_fp <= 6.5),
            "inflation_factor": round(naive_fp / (alpha * 100.0), 2),
        },
        {
            "strategy": "bonferroni_peeking",
            "label": "Bonferroni Peeking (alpha / K)",
            "final_look_z_threshold": round(z_bonf, 4),
            "empirical_type1_error_pct": bonf_fp,
            "controls_alpha": bool(bonf_fp <= 6.5),
            "inflation_factor": round(bonf_fp / (alpha * 100.0), 2),
        },
        {
            "strategy": "obrien_fleming_spending",
            "label": "O'Brien-Fleming Alpha-Spending",
            "final_look_z_threshold": round(float(z_obf[-1]), 4),
            "empirical_type1_error_pct": obf_fp,
            "controls_alpha": bool(obf_fp <= 6.5),
            "inflation_factor": round(obf_fp / (alpha * 100.0), 2),
        },
        {
            "strategy": "always_valid_msprt",
            "label": "Always-Valid mSPRT",
            "final_look_z_threshold": round(float(z_msprt[-1]), 4),
            "empirical_type1_error_pct": msprt_fp,
            "controls_alpha": bool(msprt_fp <= 6.5),
            "inflation_factor": round(msprt_fp / (alpha * 100.0), 2),
        },
    ]

    return {
        "n_experiments": int(n_exp),
        "n_looks": int(n_looks),
        "n_per_arm_total": int(sim_data.n_per_arm_total),
        "nominal_alpha_pct": round(alpha * 100.0, 2),
        "strategies": strategies,
        "obrien_fleming_boundaries": obf,
        "msprt_z_boundaries": [round(float(v), 4) for v in z_msprt],
        "cumulative_fp_by_look": {
            "looks": list(range(1, n_looks + 1)),
            "naive_peeking_pct": naive_curve,
            "bonferroni_pct": bonf_curve,
            "obrien_fleming_pct": obf_curve,
            "always_valid_msprt_pct": msprt_curve,
        },
    }


def compute_power_and_mde(
    baseline_mean: float,
    baseline_std: float,
    mde_relative_pct: float = 3.0,
    alpha: float = 0.05,
    power: float = 0.80,
    cuped_r: float = 0.75,
    daily_users_total: int = 2_000,
    fixed_n_per_arm: int | None = None,
) -> dict[str, Any]:
    """Compute required sample size, runtime days, and achievable MDE: Standard vs CUPED."""
    if baseline_mean <= 0 or baseline_std <= 0:
        raise ValueError("baseline_mean and baseline_std must be strictly positive.")
    if not (0.0 < alpha < 0.5) or not (0.5 <= power < 0.999):
        raise ValueError("alpha must be in (0, 0.5) and power in [0.5, 0.999).")
    if not (-0.99 < cuped_r < 0.99):
        raise ValueError("cuped_r must be strictly inside (-0.99, 0.99).")
    if mde_relative_pct <= 0:
        raise ValueError("mde_relative_pct must be strictly positive.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    mde_abs = baseline_mean * (mde_relative_pct / 100.0)

    var_reduction = cuped_r**2
    cuped_std = baseline_std * np.sqrt(1.0 - var_reduction)

    n_std_per_arm = int(np.ceil(2.0 * ((z_alpha + z_beta) ** 2) * (baseline_std**2) / (mde_abs**2)))
    n_cuped_per_arm = int(np.ceil(2.0 * ((z_alpha + z_beta) ** 2) * (cuped_std**2) / (mde_abs**2)))

    days_std = (2 * n_std_per_arm) / max(daily_users_total, 1)
    days_cuped = (2 * n_cuped_per_arm) / max(daily_users_total, 1)

    sample_savings_pct = (1.0 - n_cuped_per_arm / n_std_per_arm) * 100.0 if n_std_per_arm > 0 else 0.0

    fixed_eval = None
    if fixed_n_per_arm is not None and fixed_n_per_arm > 0:
        mde_std_abs = (z_alpha + z_beta) * np.sqrt(2.0 / fixed_n_per_arm) * baseline_std
        mde_cuped_abs = (z_alpha + z_beta) * np.sqrt(2.0 / fixed_n_per_arm) * cuped_std
        fixed_eval = {
            "n_per_arm": int(fixed_n_per_arm),
            "standard_mde_abs": round(float(mde_std_abs), 4),
            "standard_mde_rel_pct": round(float(mde_std_abs / baseline_mean * 100.0), 3),
            "cuped_mde_abs": round(float(mde_cuped_abs), 4),
            "cuped_mde_rel_pct": round(float(mde_cuped_abs / baseline_mean * 100.0), 3),
            "mde_reduction_pct": round(float((1.0 - mde_cuped_abs / mde_std_abs) * 100.0), 2),
        }

    return {
        "inputs": {
            "baseline_mean": float(baseline_mean),
            "baseline_std": float(baseline_std),
            "target_mde_relative_pct": float(mde_relative_pct),
            "target_mde_abs": round(float(mde_abs), 4),
            "alpha": float(alpha),
            "power": float(power),
            "cuped_r": float(cuped_r),
            "daily_users_total": int(daily_users_total),
        },
        "standard": {
            "n_per_arm": n_std_per_arm,
            "total_users": 2 * n_std_per_arm,
            "estimated_days": round(float(days_std), 2),
        },
        "cuped": {
            "n_per_arm": n_cuped_per_arm,
            "total_users": 2 * n_cuped_per_arm,
            "estimated_days": round(float(days_cuped), 2),
            "variance_reduction_pct": round(float(var_reduction * 100.0), 2),
            "sample_savings_pct": round(float(sample_savings_pct), 2),
            "days_saved": round(float(days_std - days_cuped), 2),
            "effective_sample_size_multiplier": round(float(1.0 / (1.0 - var_reduction)), 3),
        },
        "fixed_sample_mde": fixed_eval,
    }


def analyze_ab_experiment(
    df: pd.DataFrame,
    experiment_name: str = "Pricing & Onboarding Redesign",
    expected_treatment_share: float = 0.50,
    alpha: float = 0.05,
    srm_alpha: float = 0.001,
) -> dict[str, Any]:
    """Run the full production experimentation readout pipeline with DuckDB analytics.

    Evaluates:
      1. Sample Ratio Mismatch (SRM) gate
      2. Primary metric (`revenue`): Welch t-test, Mann-Whitney U, CUPED (pooled & cross-fit)
      3. Ratio metrics via Delta Method: CTR (`clicks/sessions`) and Revenue-per-Session
      4. Guardrail metrics (`had_error`, `latency_ms`, `unsubscribed`) with BH-FDR & Holm
      5. DuckDB variant summary, segment heterogeneity, and 14-day cumulative trajectory
      6. Final automated Ship / Hold / Block decision with clear rationale
    """
    ctrl = df[df["variant"] == "control"]
    trt = df[df["variant"] == "treatment"]

    srm = check_srm(
        n_control=len(ctrl),
        n_treatment=len(trt),
        expected_treatment_share=expected_treatment_share,
        alpha=srm_alpha,
    )

    cuped_pooled = cuped_adjustment(
        y_control=ctrl["revenue"].to_numpy(),
        y_treatment=trt["revenue"].to_numpy(),
        x_control=ctrl["pre_period_revenue"].to_numpy(),
        x_treatment=trt["pre_period_revenue"].to_numpy(),
        alpha=alpha,
        mode="pooled",
    )
    cuped_cross_fit = cuped_adjustment(
        y_control=ctrl["revenue"].to_numpy(),
        y_treatment=trt["revenue"].to_numpy(),
        x_control=ctrl["pre_period_revenue"].to_numpy(),
        x_treatment=trt["pre_period_revenue"].to_numpy(),
        alpha=alpha,
        mode="cross_fit",
    )
    mwu = mann_whitney_test(
        y_control=ctrl["revenue"].to_numpy(),
        y_treatment=trt["revenue"].to_numpy(),
        alpha=alpha,
    )

    ctr_ratio = delta_method_ratio_test(
        num_control=ctrl["clicks"].to_numpy(),
        den_control=ctrl["sessions"].to_numpy(),
        num_treatment=trt["clicks"].to_numpy(),
        den_treatment=trt["sessions"].to_numpy(),
        alpha=alpha,
    )
    rps_ratio = delta_method_ratio_test(
        num_control=ctrl["revenue"].to_numpy(),
        den_control=ctrl["sessions"].to_numpy(),
        num_treatment=trt["revenue"].to_numpy(),
        den_treatment=trt["sessions"].to_numpy(),
        alpha=alpha,
    )

    # Guardrails: higher is worse for all three (error rate, latency, unsubscribe rate)
    guardrail_specs = [
        ("error_rate", "had_error", "Client Error Rate", 0.003),
        ("latency_ms", "latency_ms", "P50/Mean Latency (ms)", 12.0),
        ("unsubscribe_rate", "unsubscribed", "Unsubscribe Rate", 0.004),
    ]
    guardrails_raw: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    for key, col, label, max_tolerable_degradation in guardrail_specs:
        res = welch_ttest(ctrl[col].to_numpy(), trt[col].to_numpy(), alpha=alpha)
        raw_pvals.append(float(res["p_value"]))
        guardrails_raw.append(
            {
                "metric": key,
                "label": label,
                "control_mean": res["control_mean"],
                "treatment_mean": res["treatment_mean"],
                "abs_diff": res["abs_lift"],
                "rel_diff_pct": res["rel_lift_pct"],
                "p_value": res["p_value"],
                "ci_high": res["ci_high"],
                "max_tolerable_degradation": max_tolerable_degradation,
            }
        )

    bh_adj = adjust_pvalues(raw_pvals, method="bh", alpha=alpha)
    holm_adj = adjust_pvalues(raw_pvals, method="holm", alpha=alpha)

    guardrail_breached = False
    for idx, g in enumerate(guardrails_raw):
        g["p_value_bh"] = round(float(bh_adj["adjusted_p_values"][idx]), 6)
        g["p_value_holm"] = round(float(holm_adj["adjusted_p_values"][idx]), 6)
        # Breached only if statistically significantly worse (positive diff & BH-adjusted p < alpha)
        # AND exceeds practical non-inferiority threshold
        breached = bool(
            g["abs_diff"] > 0
            and bh_adj["adjusted_p_values"][idx] < alpha
            and g["abs_diff"] >= g["max_tolerable_degradation"]
        )
        g["status"] = "FAIL" if breached else "PASS"
        if breached:
            guardrail_breached = True

    # DuckDB analytics layer
    warehouse = ExperimentWarehouse()
    try:
        warehouse.register_ab_experiment(df)
        variant_sql = warehouse.variant_summary()
        segment_sql = warehouse.segment_summary()
        daily_sql = warehouse.daily_trajectory()
    finally:
        warehouse.close()

    # Decision policy: SRM gate -> Guardrail gate -> CUPED primary significance gate
    cuped_sig = bool(cuped_pooled["adjusted"]["significant"])
    cuped_positive = float(cuped_pooled["adjusted"]["abs_lift"]) > 0.0
    raw_sig = bool(cuped_pooled["unadjusted"]["significant"])

    if srm["srm_detected"]:
        decision = "BLOCK"
        rationale = (
            f"Sample Ratio Mismatch detected ({srm['observed_treatment_share']*100:.2f}% treatment vs "
            f"{srm['expected_treatment_share']*100:.1f}% expected, chi2={srm['chi2_stat']}, "
            f"p={srm['p_value']:.2e}). Experiment results are invalid until randomization/logging bug is fixed."
        )
    elif guardrail_breached:
        decision = "BLOCK"
        failed = [g["label"] for g in guardrails_raw if g["status"] == "FAIL"]
        rationale = (
            f"Guardrail regression detected on {', '.join(failed)} after Benjamini-Hochberg FDR "
            "correction. Hold launch and remediate reliability/user-harm impact."
        )
    elif cuped_sig and cuped_positive:
        decision = "SHIP"
        if not raw_sig:
            rationale = (
                f"SRM & all guardrails passed. Unadjusted Welch t-test was borderline "
                f"(p={cuped_pooled['unadjusted']['p_value']:.4f}), but CUPED reduced variance by "
                f"{cuped_pooled['empirical_var_reduction_pct']:.1f}% ({cuped_pooled['effective_sample_size_multiplier']:.2f}x ESS) "
                f"and confirmed a +{cuped_pooled['adjusted']['rel_lift_pct']:.2f}% revenue lift "
                f"(p={cuped_pooled['adjusted']['p_value']:.4f})."
            )
        else:
            rationale = (
                f"SRM & all guardrails passed. Primary revenue lift of "
                f"+{cuped_pooled['adjusted']['rel_lift_pct']:.2f}% is statistically significant "
                f"(CUPED p={cuped_pooled['adjusted']['p_value']:.4f}, variance reduction "
                f"{cuped_pooled['empirical_var_reduction_pct']:.1f}%)."
            )
    elif cuped_sig and not cuped_positive:
        decision = "BLOCK"
        rationale = (
            f"Statistically significant negative primary metric impact "
            f"({cuped_pooled['adjusted']['rel_lift_pct']:.2f}%, CUPED p={cuped_pooled['adjusted']['p_value']:.4f})."
        )
    else:
        decision = "HOLD"
        rationale = (
            f"SRM & guardrails passed, but primary metric lift ({cuped_pooled['adjusted']['rel_lift_pct']:.2f}%) "
            f"has not reached statistical significance (CUPED p={cuped_pooled['adjusted']['p_value']:.4f})."
        )

    return {
        "experiment_name": experiment_name,
        "decision": decision,
        "decision_rationale": rationale,
        "srm": srm,
        "primary_metric": {
            "metric": "revenue",
            "cuped_pooled": cuped_pooled,
            "cuped_cross_fit": cuped_cross_fit,
            "mann_whitney": mwu,
        },
        "ratio_metrics": {
            "ctr": ctr_ratio,
            "revenue_per_session": rps_ratio,
        },
        "guardrails": guardrails_raw,
        "duckdb_analytics": {
            "variant_summary": variant_sql,
            "segment_summary": segment_sql,
            "daily_trajectory": daily_sql,
        },
    }
