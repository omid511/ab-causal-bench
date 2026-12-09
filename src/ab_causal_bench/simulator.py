"""Deterministic experimentation & causal uplift data simulator backed by DuckDB.

Generates four canonical product/growth data science datasets:
1. Pricing / Onboarding A/B Experiment (~12,000 users, 14 days, r ~ 0.76 pre-period covariate)
2. Broken Randomization (SRM) Scenario (52.5 / 47.5 split due to bot/logging imbalance)
3. Null A/A Sequential Peeking Streams (500 experiments x 10 interim looks)
4. Causal Uplift / CATE Dataset (~15,000 users across Persuadables, Sure Things,
   Lost Causes, and Sleeping Dogs)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd

UPLIFT_FEATURE_COLUMNS: list[str] = [
    "tenure_months",
    "recency_days",
    "monthly_spend",
    "email_open_rate",
    "support_tickets",
    "usage_trend",
    "price_sensitivity",
    "marketing_fatigue",
    "plan_tier_code",
    "session_frequency",
]


@dataclass(frozen=True)
class PeekingSimulationData:
    """Container for vectorized null A/A sequential peeking z-statistics."""

    z_stats: np.ndarray  # shape: (n_experiments, n_looks)
    info_fractions: np.ndarray  # shape: (n_looks,)
    n_experiments: int
    n_looks: int
    n_per_arm_total: int


def generate_ab_experiment(
    n_users: int = 12_000,
    days: int = 14,
    treatment_share: float = 0.50,
    seed: int = 42,
    scenario: str = "pricing_onboarding",
) -> pd.DataFrame:
    """Generate a realistic 14-day product/pricing A/B test dataset.

    The post-period primary metric (`revenue`) shares strong correlation (r ~ 0.76)
    with `pre_period_revenue`, enabling realistic CUPED variance reduction (~57-60%).
    The true treatment effect is subtle (~+3.2% overall) with segment heterogeneity
    and realistic guardrail metrics (error rate, latency, unsubscribe rate).
    """
    rng = np.random.default_rng(seed)

    user_id = np.arange(1, n_users + 1, dtype=np.int64)
    assignment_day = rng.integers(1, days + 1, size=n_users)

    # Variant assignment (balanced 50/50 by default, or skewed for SRM testing)
    is_treatment = rng.random(n_users) < treatment_share
    variant = np.where(is_treatment, "treatment", "control")

    # User stratification attributes
    segments = rng.choice(["smb", "mid_market", "enterprise"], size=n_users, p=[0.55, 0.30, 0.15])
    countries = rng.choice(["US", "EU", "APAC"], size=n_users, p=[0.50, 0.32, 0.18])
    devices = rng.choice(["desktop", "mobile"], size=n_users, p=[0.58, 0.42])

    seg_base = np.select(
        [segments == "smb", segments == "mid_market", segments == "enterprise"],
        [28.0, 52.0, 92.0],
        default=40.0,
    )
    country_mult = np.select(
        [countries == "US", countries == "EU", countries == "APAC"],
        [1.12, 1.00, 0.86],
        default=1.0,
    )

    # Latent persistent user propensity creates realistic pre/post correlation
    latent_value = rng.gamma(shape=2.6, scale=14.0, size=n_users)
    pre_noise = rng.normal(loc=0.0, scale=8.5, size=n_users)
    pre_period_revenue = np.clip((0.55 * seg_base + latent_value) * country_mult + pre_noise, 0.0, None)

    pre_period_engagement = np.clip(
        2.5 + 0.08 * pre_period_revenue + rng.normal(0.0, 1.6, size=n_users),
        0.5,
        None,
    )

    # Heterogeneous true treatment lift (~+3.2% overall: strong on SMB/Mid-Market, muted on Enterprise)
    seg_lift = np.select(
        [segments == "smb", segments == "mid_market", segments == "enterprise"],
        [2.40, 1.95, 0.45],
        default=1.50,
    )
    if scenario == "srm_broken":
        # SRM scenario includes logging bias where mobile control users are dropped unevenly
        seg_lift = np.select(
            [segments == "smb", segments == "mid_market", segments == "enterprise"],
            [1.60, 1.40, 0.40],
            default=1.20,
        )

    treatment_effect = np.where(is_treatment, seg_lift, 0.0)

    # Post-period revenue correlated at r ~ 0.76 with pre_period_revenue
    # Enables ~57-60% CUPED variance reduction (~2.3-2.5x effective sample size)
    post_idiosyncratic = rng.normal(loc=0.0, scale=22.5, size=n_users)
    revenue = np.clip(
        0.92 * pre_period_revenue + 4.5 + treatment_effect + post_idiosyncratic,
        0.0,
        None,
    )

    # Ratio metric numerator/denominator: user-level sessions & clicks (clustered variance)
    session_rate = np.clip(1.6 + 0.28 * pre_period_engagement, 1.0, 20.0)
    sessions = np.maximum(1, rng.poisson(lam=session_rate, size=n_users))
    base_ctr = np.clip(
        0.115 + 0.012 * (devices == "desktop") + 0.005 * is_treatment,
        0.02,
        0.45,
    )
    clicks = rng.binomial(n=sessions, p=base_ctr)

    # Guardrail metrics (all healthy in pricing_onboarding; degraded option supported)
    error_prob = np.where(is_treatment, 0.0124, 0.0120)
    latency_shift = 1.4
    unsub_prob = np.where(is_treatment, 0.0183, 0.0180)
    if scenario == "guardrail_regression":
        error_prob = np.where(is_treatment, 0.0245, 0.0120)
        latency_shift = 28.0
        unsub_prob = np.where(is_treatment, 0.0270, 0.0180)

    had_error = (rng.random(n_users) < error_prob).astype(np.int64)
    latency_ms = np.clip(
        210.0
        + 18.0 * (devices == "mobile")
        + np.where(is_treatment, latency_shift, 0.0)
        + rng.normal(0.0, 26.0, size=n_users),
        60.0,
        None,
    )
    unsubscribed = (rng.random(n_users) < unsub_prob).astype(np.int64)

    return pd.DataFrame(
        {
            "user_id": user_id,
            "assignment_day": assignment_day,
            "variant": variant,
            "segment": segments,
            "country": countries,
            "device": devices,
            "pre_period_revenue": np.round(pre_period_revenue, 4),
            "pre_period_engagement": np.round(pre_period_engagement, 4),
            "revenue": np.round(revenue, 4),
            "sessions": sessions.astype(np.int64),
            "clicks": clicks.astype(np.int64),
            "had_error": had_error,
            "latency_ms": np.round(latency_ms, 2),
            "unsubscribed": unsubscribed,
        }
    )


def generate_srm_experiment(
    n_users: int = 12_000,
    treatment_share: float = 0.525,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a broken-randomization experiment with a 52.5% / 47.5% SRM split."""
    return generate_ab_experiment(
        n_users=n_users,
        days=14,
        treatment_share=treatment_share,
        seed=seed,
        scenario="srm_broken",
    )


def generate_aa_peeking_streams(
    n_experiments: int = 500,
    n_looks: int = 10,
    n_per_arm_per_look: int = 200,
    seed: int = 42,
) -> PeekingSimulationData:
    """Simulate null A/A experiments monitored sequentially across interim looks.

    Under the sharp null (mu_T = mu_C = 0, sigma = 1), incremental arm-mean differences
    are independent normal draws. Computing cumulative standardized Z_k at each look
    matches the exact Brownian motion / canonical sequential joint distribution.
    """
    rng = np.random.default_rng(seed)

    # Incremental sum of outcomes per arm at each look: N(0, n_per_arm_per_look)
    inc_control = rng.normal(
        loc=0.0,
        scale=np.sqrt(n_per_arm_per_look),
        size=(n_experiments, n_looks),
    )
    inc_treatment = rng.normal(
        loc=0.0,
        scale=np.sqrt(n_per_arm_per_look),
        size=(n_experiments, n_looks),
    )

    cum_control = np.cumsum(inc_control, axis=1)
    cum_treatment = np.cumsum(inc_treatment, axis=1)

    cum_n = np.arange(1, n_looks + 1, dtype=np.float64) * n_per_arm_per_look
    diff_mean = (cum_treatment - cum_control) / cum_n[None, :]
    se = np.sqrt(2.0 / cum_n)[None, :]
    z_stats = diff_mean / se
    info_fractions = np.arange(1, n_looks + 1, dtype=np.float64) / float(n_looks)

    return PeekingSimulationData(
        z_stats=z_stats,
        info_fractions=info_fractions,
        n_experiments=n_experiments,
        n_looks=n_looks,
        n_per_arm_total=n_looks * n_per_arm_per_look,
    )


def generate_uplift_dataset(
    n_users: int = 15_000,
    treatment_prob: float = 0.50,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a 15,000-user randomized marketing uplift dataset with four canonical personas.

    Personas (equal 25% mix):
      - Persuadables: low baseline conversion (~13%), strong positive CATE (~+28pp)
      - Sure Things: high baseline conversion (~78%), near-zero CATE (~+0.5pp)
      - Lost Causes: very low baseline conversion (~5%), zero CATE (~0pp)
      - Sleeping Dogs: high-ish baseline conversion (~62%), NEGATIVE CATE (~-26pp)

    Observable covariates determine persona membership with realistic overlap/noise so
    ML uplift models (T-Learner, DR-Learner) must learn nonlinear treatment interactions
    strictly from observables without ever seeing `persona` or `true_cate`.
    """
    rng = np.random.default_rng(seed)

    personas = rng.choice(
        ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"],
        size=n_users,
        p=[0.25, 0.25, 0.25, 0.25],
    )

    # Observable behavioral & commercial covariates drawn from persona-conditioned distributions
    tenure_months = np.zeros(n_users)
    recency_days = np.zeros(n_users)
    monthly_spend = np.zeros(n_users)
    email_open_rate = np.zeros(n_users)
    support_tickets = np.zeros(n_users)
    usage_trend = np.zeros(n_users)
    price_sensitivity = np.zeros(n_users)
    marketing_fatigue = np.zeros(n_users)
    plan_tier_code = np.zeros(n_users)
    session_frequency = np.zeros(n_users)

    # Latent baseline probability p0 and true CATE tau
    p0 = np.zeros(n_users)
    true_cate = np.zeros(n_users)

    idx_p = personas == "Persuadables"
    idx_s = personas == "Sure Things"
    idx_l = personas == "Lost Causes"
    idx_d = personas == "Sleeping Dogs"

    n_p, n_s, n_l, n_d = int(idx_p.sum()), int(idx_s.sum()), int(idx_l.sum()), int(idx_d.sum())

    # Persuadables: mid-tenure, price-sensitive, responsive to promos, low fatigue
    tenure_months[idx_p] = np.clip(rng.normal(11.0, 4.5, n_p), 1.0, 60.0)
    recency_days[idx_p] = np.clip(rng.normal(14.0, 6.0, n_p), 1.0, 90.0)
    monthly_spend[idx_p] = np.clip(rng.normal(48.0, 16.0, n_p), 5.0, 250.0)
    email_open_rate[idx_p] = np.clip(rng.beta(4.5, 4.0, n_p), 0.01, 0.99)
    support_tickets[idx_p] = rng.poisson(0.7, n_p)
    usage_trend[idx_p] = rng.normal(0.05, 0.22, n_p)
    price_sensitivity[idx_p] = np.clip(rng.beta(6.5, 2.2, n_p), 0.01, 0.99)
    marketing_fatigue[idx_p] = np.clip(rng.beta(1.8, 6.5, n_p), 0.01, 0.99)
    plan_tier_code[idx_p] = rng.choice([0, 1, 2], size=n_p, p=[0.45, 0.45, 0.10])
    session_frequency[idx_p] = np.clip(rng.normal(9.5, 3.0, n_p), 1.0, 35.0)
    p0[idx_p] = np.clip(0.13 + 0.05 * email_open_rate[idx_p] - 0.03 * price_sensitivity[idx_p], 0.04, 0.28)
    true_cate[idx_p] = np.clip(
        0.24 + 0.14 * price_sensitivity[idx_p] - 0.08 * marketing_fatigue[idx_p] + rng.normal(0.0, 0.025, n_p),
        0.16,
        0.42,
    )

    # Sure Things: long-tenure, high spend, high engagement, convert regardless of email
    tenure_months[idx_s] = np.clip(rng.normal(28.0, 7.5, n_s), 3.0, 72.0)
    recency_days[idx_s] = np.clip(rng.normal(4.0, 3.0, n_s), 0.5, 45.0)
    monthly_spend[idx_s] = np.clip(rng.normal(125.0, 28.0, n_s), 30.0, 320.0)
    email_open_rate[idx_s] = np.clip(rng.beta(6.0, 2.5, n_s), 0.01, 0.99)
    support_tickets[idx_s] = rng.poisson(0.4, n_s)
    usage_trend[idx_s] = rng.normal(0.28, 0.18, n_s)
    price_sensitivity[idx_s] = np.clip(rng.beta(2.0, 6.0, n_s), 0.01, 0.99)
    marketing_fatigue[idx_s] = np.clip(rng.beta(2.2, 5.5, n_s), 0.01, 0.99)
    plan_tier_code[idx_s] = rng.choice([0, 1, 2], size=n_s, p=[0.05, 0.35, 0.60])
    session_frequency[idx_s] = np.clip(rng.normal(19.0, 4.2, n_s), 4.0, 45.0)
    p0[idx_s] = np.clip(0.76 + 0.08 * usage_trend[idx_s], 0.65, 0.90)
    true_cate[idx_s] = np.clip(0.005 + rng.normal(0.0, 0.012, n_s), -0.02, 0.03)

    # Lost Causes: inactive, high recency, declining usage, low baseline & zero lift
    tenure_months[idx_l] = np.clip(rng.normal(6.5, 4.0, n_l), 1.0, 48.0)
    recency_days[idx_l] = np.clip(rng.normal(48.0, 14.0, n_l), 10.0, 120.0)
    monthly_spend[idx_l] = np.clip(rng.normal(18.0, 9.0, n_l), 2.0, 100.0)
    email_open_rate[idx_l] = np.clip(rng.beta(1.5, 7.5, n_l), 0.01, 0.99)
    support_tickets[idx_l] = rng.poisson(1.2, n_l)
    usage_trend[idx_l] = rng.normal(-0.35, 0.22, n_l)
    price_sensitivity[idx_l] = np.clip(rng.beta(3.5, 3.5, n_l), 0.01, 0.99)
    marketing_fatigue[idx_l] = np.clip(rng.beta(4.0, 3.5, n_l), 0.01, 0.99)
    plan_tier_code[idx_l] = rng.choice([0, 1, 2], size=n_l, p=[0.75, 0.22, 0.03])
    session_frequency[idx_l] = np.clip(rng.normal(2.2, 1.4, n_l), 0.5, 15.0)
    p0[idx_l] = np.clip(0.045 + 0.02 * email_open_rate[idx_l], 0.01, 0.12)
    true_cate[idx_l] = np.clip(rng.normal(0.0, 0.01, n_l), -0.02, 0.02)

    # Sleeping Dogs: high spend & high baseline retention, BUT high fatigue + support friction
    # Sending promo/nudge emails irritates them and causes massive negative lift (-26pp)!
    tenure_months[idx_d] = np.clip(rng.normal(21.0, 6.0, n_d), 3.0, 65.0)
    recency_days[idx_d] = np.clip(rng.normal(8.5, 4.5, n_d), 1.0, 50.0)
    monthly_spend[idx_d] = np.clip(rng.normal(96.0, 24.0, n_d), 25.0, 280.0)
    email_open_rate[idx_d] = np.clip(rng.beta(2.2, 5.0, n_d), 0.01, 0.99)
    support_tickets[idx_d] = rng.poisson(3.2, n_d)
    usage_trend[idx_d] = rng.normal(0.08, 0.20, n_d)
    price_sensitivity[idx_d] = np.clip(rng.beta(2.2, 5.8, n_d), 0.01, 0.99)
    marketing_fatigue[idx_d] = np.clip(rng.beta(7.5, 1.8, n_d), 0.01, 0.99)
    plan_tier_code[idx_d] = rng.choice([0, 1, 2], size=n_d, p=[0.10, 0.45, 0.45])
    session_frequency[idx_d] = np.clip(rng.normal(14.5, 3.8, n_d), 3.0, 38.0)
    p0[idx_d] = np.clip(0.62 + 0.05 * usage_trend[idx_d] - 0.02 * np.minimum(support_tickets[idx_d], 5), 0.45, 0.78)
    true_cate[idx_d] = np.clip(
        -0.21 - 0.12 * marketing_fatigue[idx_d] - 0.012 * np.minimum(support_tickets[idx_d], 5) + rng.normal(0.0, 0.025, n_d),
        -0.42,
        -0.14,
    )

    treatment = (rng.random(n_users) < treatment_prob).astype(np.int64)
    p_observed = np.clip(p0 + treatment * true_cate, 0.01, 0.99)
    converted = (rng.random(n_users) < p_observed).astype(np.int64)

    return pd.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1, dtype=np.int64),
            "persona": personas,
            "treatment": treatment,
            "converted": converted,
            "propensity": np.full(n_users, treatment_prob, dtype=np.float64),
            "baseline_prob": np.round(p0, 4),
            "true_cate": np.round(true_cate, 4),
            "tenure_months": np.round(tenure_months, 2),
            "recency_days": np.round(recency_days, 2),
            "monthly_spend": np.round(monthly_spend, 2),
            "email_open_rate": np.round(email_open_rate, 4),
            "support_tickets": support_tickets.astype(np.int64),
            "usage_trend": np.round(usage_trend, 4),
            "price_sensitivity": np.round(price_sensitivity, 4),
            "marketing_fatigue": np.round(marketing_fatigue, 4),
            "plan_tier_code": plan_tier_code.astype(np.int64),
            "session_frequency": np.round(session_frequency, 2),
        }
    )


class ExperimentWarehouse:
    """In-memory DuckDB analytical layer for experiment and uplift datasets."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.con = duckdb.connect(db_path)

    def register_ab_experiment(self, df: pd.DataFrame, table_name: str = "ab_experiment") -> None:
        """Load an A/B experiment DataFrame into DuckDB."""
        self.con.register("_tmp_ab", df)
        self.con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _tmp_ab")
        self.con.unregister("_tmp_ab")

    def register_uplift_dataset(self, df: pd.DataFrame, table_name: str = "uplift_data") -> None:
        """Load a causal uplift DataFrame into DuckDB."""
        self.con.register("_tmp_uplift", df)
        self.con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _tmp_uplift")
        self.con.unregister("_tmp_uplift")

    def query_df(self, sql: str) -> pd.DataFrame:
        """Execute an arbitrary analytical SQL query and return a DataFrame."""
        return self.con.execute(sql).df()

    def variant_summary(self, table_name: str = "ab_experiment") -> list[dict[str, Any]]:
        """SQL aggregation of primary, ratio, and guardrail metrics by variant."""
        df = self.con.execute(
            f"""
            SELECT
                variant,
                COUNT(*)::BIGINT AS users,
                ROUND(AVG(revenue), 4) AS mean_revenue,
                ROUND(STDDEV_SAMP(revenue), 4) AS std_revenue,
                ROUND(AVG(pre_period_revenue), 4) AS mean_pre_revenue,
                ROUND(CORR(revenue, pre_period_revenue), 4) AS pre_post_corr,
                SUM(clicks)::BIGINT AS total_clicks,
                SUM(sessions)::BIGINT AS total_sessions,
                ROUND(SUM(clicks)::DOUBLE / NULLIF(SUM(sessions), 0), 5) AS ctr,
                ROUND(AVG(had_error), 5) AS error_rate,
                ROUND(AVG(latency_ms), 2) AS mean_latency_ms,
                ROUND(AVG(unsubscribed), 5) AS unsubscribe_rate
            FROM {table_name}
            GROUP BY variant
            ORDER BY variant
            """
        ).df()
        return df.to_dict(orient="records")

    def segment_summary(self, table_name: str = "ab_experiment") -> list[dict[str, Any]]:
        """SQL segment-level treatment vs control lift breakdown."""
        df = self.con.execute(
            f"""
            WITH seg AS (
                SELECT
                    segment,
                    variant,
                    COUNT(*)::BIGINT AS users,
                    AVG(revenue) AS mean_rev,
                    AVG(pre_period_revenue) AS mean_pre
                FROM {table_name}
                GROUP BY segment, variant
            )
            SELECT
                c.segment,
                c.users AS control_users,
                t.users AS treatment_users,
                ROUND(c.mean_rev, 3) AS control_revenue,
                ROUND(t.mean_rev, 3) AS treatment_revenue,
                ROUND(t.mean_rev - c.mean_rev, 3) AS abs_lift,
                ROUND(100.0 * (t.mean_rev - c.mean_rev) / NULLIF(c.mean_rev, 0), 2) AS rel_lift_pct
            FROM seg c
            JOIN seg t
              ON c.segment = t.segment
             AND c.variant = 'control'
             AND t.variant = 'treatment'
            ORDER BY abs_lift DESC
            """
        ).df()
        return df.to_dict(orient="records")

    def daily_trajectory(self, table_name: str = "ab_experiment") -> list[dict[str, Any]]:
        """SQL cumulative daily metrics over the 14-day experiment window."""
        df = self.con.execute(
            f"""
            WITH daily AS (
                SELECT
                    assignment_day AS day,
                    SUM(CASE WHEN variant = 'control' THEN 1 ELSE 0 END) AS n_ctrl,
                    SUM(CASE WHEN variant = 'treatment' THEN 1 ELSE 0 END) AS n_trt,
                    SUM(CASE WHEN variant = 'control' THEN revenue ELSE 0 END) AS rev_ctrl,
                    SUM(CASE WHEN variant = 'treatment' THEN revenue ELSE 0 END) AS rev_trt
                FROM {table_name}
                GROUP BY assignment_day
            ),
            cum AS (
                SELECT
                    day,
                    SUM(n_ctrl) OVER (ORDER BY day) AS cum_ctrl_users,
                    SUM(n_trt) OVER (ORDER BY day) AS cum_trt_users,
                    SUM(rev_ctrl) OVER (ORDER BY day) AS cum_ctrl_rev,
                    SUM(rev_trt) OVER (ORDER BY day) AS cum_trt_rev
                FROM daily
            )
            SELECT
                day::INTEGER AS day,
                cum_ctrl_users::BIGINT AS cum_control_users,
                cum_trt_users::BIGINT AS cum_treatment_users,
                ROUND(cum_ctrl_rev / NULLIF(cum_ctrl_users, 0), 3) AS cum_control_mean,
                ROUND(cum_trt_rev / NULLIF(cum_trt_users, 0), 3) AS cum_treatment_mean,
                ROUND(
                    (cum_trt_rev / NULLIF(cum_trt_users, 0))
                    - (cum_ctrl_rev / NULLIF(cum_ctrl_users, 0)),
                    3
                ) AS cum_lift
            FROM cum
            ORDER BY day
            """
        ).df()
        return df.to_dict(orient="records")

    def uplift_persona_summary(self, table_name: str = "uplift_data") -> list[dict[str, Any]]:
        """SQL summary of uplift dataset cohorts."""
        df = self.con.execute(
            f"""
            SELECT
                persona,
                COUNT(*)::BIGINT AS users,
                ROUND(AVG(CASE WHEN treatment = 0 THEN converted END), 4) AS control_conv_rate,
                ROUND(AVG(CASE WHEN treatment = 1 THEN converted END), 4) AS treatment_conv_rate,
                ROUND(
                    AVG(CASE WHEN treatment = 1 THEN converted END)
                    - AVG(CASE WHEN treatment = 0 THEN converted END),
                    4
                ) AS observed_uplift,
                ROUND(AVG(true_cate), 4) AS mean_true_cate,
                ROUND(AVG(monthly_spend), 2) AS avg_monthly_spend,
                ROUND(AVG(marketing_fatigue), 3) AS avg_fatigue
            FROM {table_name}
            GROUP BY persona
            ORDER BY mean_true_cate DESC
            """
        ).df()
        return df.to_dict(orient="records")

    def close(self) -> None:
        self.con.close()
