"""Causal Uplift / Heterogeneous Treatment Effect (CATE) modeling & evaluation.

Compares four targeting strategies on a strictly held-out test split:
  1. Random Targeting baseline
  2. Naive Outcome / Propensity Targeting (LightGBM predicting P(Y=1 | X))
  3. T-Learner (LightGBM: tau_hat(x) = mu_1(x) - mu_0(x))
  4. DR-Learner (Doubly Robust AIPW Pseudo-Outcome with LightGBM + K-fold Cross-Fitting)

Evaluates using Qini curves, AUUC, Qini Coefficient, Top-30% Incremental Conversion &
Net Profit Lift, CATE RMSE, and Sleeping-Dog Avoidance Rate.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from ab_causal_bench.simulator import UPLIFT_FEATURE_COLUMNS, ExperimentWarehouse


def _make_lgb_classifier(seed: int) -> lgb.LGBMClassifier:
    """Fast, deterministic, CPU-only LightGBM classifier with conservative regularization."""
    return lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=2.0,
        n_jobs=2,
        random_state=seed,
        verbose=-1,
    )


def _make_lgb_regressor(seed: int) -> lgb.LGBMRegressor:
    """Fast, deterministic, CPU-only LightGBM regressor for DR-Learner Stage-2 CATE."""
    return lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=4,
        min_child_samples=60,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_jobs=2,
        random_state=seed,
        verbose=-1,
    )


class NaiveOutcomeModel:
    """Naive propensity/outcome targeting model predicting P(Y=1 | X) ignoring treatment."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model = _make_lgb_classifier(seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> NaiveOutcomeModel:
        self.model.fit(X, y)
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64)


class TLearner:
    """Two-model CATE estimator: tau_hat(x) = mu_1(x) - mu_0(x)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.mu0 = _make_lgb_classifier(seed)
        self.mu1 = _make_lgb_classifier(seed + 1)

    def fit(self, X: pd.DataFrame, w: np.ndarray, y: np.ndarray) -> TLearner:
        mask0 = w == 0
        mask1 = w == 1
        self.mu0.fit(X.iloc[mask0], y[mask0])
        self.mu1.fit(X.iloc[mask1], y[mask1])
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        p0 = np.asarray(self.mu0.predict_proba(X)[:, 1], dtype=np.float64)
        p1 = np.asarray(self.mu1.predict_proba(X)[:, 1], dtype=np.float64)
        return p1 - p0


class DRLearner:
    """Doubly Robust CATE Learner (Kennedy 2023) with K-fold Cross-Fitting + LightGBM.

    Stage 1 (K-fold out-of-fold nuisance estimation):
      psi_i = mu_1(X_i) - mu_0(X_i)
              + W_i * (Y_i - mu_1(X_i)) / e(X_i)
              - (1 - W_i) * (Y_i - mu_0(X_i)) / (1 - e(X_i))

    Stage 2 (final CATE regression):
      tau_hat(x) = E[psi | X = x] fit via regularized LightGBM regressor.
    """

    def __init__(self, n_splits: int = 5, seed: int = 42) -> None:
        self.n_splits = n_splits
        self.seed = seed
        self.stage2_model = _make_lgb_regressor(seed + 100)
        self.oof_pseudo_outcomes_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, w: np.ndarray, y: np.ndarray) -> DRLearner:
        n = len(y)
        mu0_hat = np.zeros(n, dtype=np.float64)
        mu1_hat = np.zeros(n, dtype=np.float64)
        e_hat = np.zeros(n, dtype=np.float64)

        strata = (w * 2 + y).astype(np.int64)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X, strata)):
            X_tr, w_tr, y_tr = X.iloc[tr_idx], w[tr_idx], y[tr_idx]
            X_val = X.iloc[val_idx]

            m0 = _make_lgb_classifier(self.seed + 10 * fold_idx + 1)
            m1 = _make_lgb_classifier(self.seed + 10 * fold_idx + 2)
            me = _make_lgb_classifier(self.seed + 10 * fold_idx + 3)

            m0.fit(X_tr.iloc[w_tr == 0], y_tr[w_tr == 0])
            m1.fit(X_tr.iloc[w_tr == 1], y_tr[w_tr == 1])
            me.fit(X_tr, w_tr)

            mu0_hat[val_idx] = m0.predict_proba(X_val)[:, 1]
            mu1_hat[val_idx] = m1.predict_proba(X_val)[:, 1]
            e_hat[val_idx] = np.clip(me.predict_proba(X_val)[:, 1], 0.05, 0.95)

        psi = (
            (mu1_hat - mu0_hat)
            + w * (y - mu1_hat) / e_hat
            - (1.0 - w) * (y - mu0_hat) / (1.0 - e_hat)
        )
        self.oof_pseudo_outcomes_ = psi
        self.stage2_model.fit(X, psi)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.stage2_model.predict(X), dtype=np.float64)


def compute_qini_curve(
    y: np.ndarray,
    w: np.ndarray,
    scores: np.ndarray,
    n_points: int = 21,
) -> dict[str, Any]:
    """Compute Qini curve, normalized AUUC, and raw Qini gain across targeting deciles.

    For top-k ranked users:
      qini_gain(k) = Y_T(k) - Y_C(k) * (N_T(k) / N_C(k))
      uplift_gain(k) = (Y_T(k)/N_T(k) - Y_C(k)/N_C(k)) * k
    """
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    s_arr = np.asarray(scores, dtype=np.float64)
    n = len(y_arr)

    order = np.argsort(-s_arr, kind="mergesort")
    y_ord = y_arr[order]
    w_ord = w_arr[order]

    cum_t = np.cumsum(w_ord)
    cum_c = np.cumsum(1.0 - w_ord)
    cum_yt = np.cumsum(y_ord * w_ord)
    cum_yc = np.cumsum(y_ord * (1.0 - w_ord))

    # Avoid division by zero at the very first few observations
    valid_c = np.maximum(cum_c, 1.0)
    valid_t = np.maximum(cum_t, 1.0)

    qini_vals = np.where(cum_c > 0, cum_yt - cum_yc * (cum_t / valid_c), 0.0)
    k_idx = np.arange(1, n + 1, dtype=np.float64)
    uplift_vals = np.where((cum_t > 0) & (cum_c > 0), (cum_yt / valid_t - cum_yc / valid_c) * k_idx, 0.0)

    # Prepend origin (0, 0)
    fracs = np.concatenate([[0.0], k_idx / float(n)])
    qini_full = np.concatenate([[0.0], qini_vals])
    uplift_full = np.concatenate([[0.0], uplift_vals])

    # Random baseline is a straight line from (0, 0) to (1, total_gain)
    qini_area = float(np.trapezoid(qini_full, fracs))
    random_qini_area = 0.5 * float(qini_full[-1])
    qini_above_random = qini_area - random_qini_area

    # Scale-normalized AUUC (average incremental conversion rate across targeting thresholds)
    auuc_normalized = float(np.trapezoid(uplift_full / float(n), fracs))

    # Sample evenly spaced points for charting / API payloads
    sample_idx = np.linspace(0, n, n_points).round().astype(int)
    curve_points = [
        {
            "fraction": round(float(fracs[i]), 4),
            "qini_incremental_conversions": round(float(qini_full[i]), 2),
            "expected_incremental_conversions": round(float(uplift_full[i]), 2),
        }
        for i in sample_idx
    ]

    return {
        "qini_area": qini_area,
        "random_qini_area": random_qini_area,
        "qini_above_random": qini_above_random,
        "auuc": auuc_normalized,
        "total_incremental_conversions_at_100pct": float(qini_full[-1]),
        "curve_points": curve_points,
    }


def evaluate_targeting_strategy(
    y_test: np.ndarray,
    w_test: np.ndarray,
    scores: np.ndarray,
    personas_test: np.ndarray,
    true_cate_test: np.ndarray,
    oracle_qini_above_random: float,
    is_cate_estimator: bool,
    top_k_fraction: float = 0.30,
    value_per_conversion: float = 100.0,
    campaign_cost_per_user: float = 4.0,
) -> dict[str, Any]:
    """Evaluate a single targeting strategy on strictly held-out test data."""
    n = len(y_test)
    top_k = max(1, int(round(n * top_k_fraction)))
    order = np.argsort(-scores, kind="mergesort")
    top_idx = order[:top_k]

    y_top = y_test[top_idx]
    w_top = w_test[top_idx]
    mask_t = w_top == 1
    mask_c = w_top == 0

    rate_t = float(np.mean(y_top[mask_t])) if np.any(mask_t) else 0.0
    rate_c = float(np.mean(y_top[mask_c])) if np.any(mask_c) else 0.0
    top30_lift_pp = (rate_t - rate_c) * 100.0
    top30_inc_conversions = (rate_t - rate_c) * top_k
    top30_net_profit = top30_inc_conversions * value_per_conversion - top_k * campaign_cost_per_user

    # Sleeping-Dog avoidance rate: fraction of all Sleeping Dogs NOT targeted in top 30%
    is_dog = personas_test == "Sleeping Dogs"
    total_dogs = int(np.sum(is_dog))
    dogs_in_top30 = int(np.sum(is_dog[top_idx]))
    dog_avoidance_rate_pct = (1.0 - dogs_in_top30 / total_dogs) * 100.0 if total_dogs > 0 else 100.0

    # Persuadables capture rate in top 30%
    is_persuadable = personas_test == "Persuadables"
    total_pers = int(np.sum(is_persuadable))
    pers_in_top30 = int(np.sum(is_persuadable[top_idx]))
    persuadable_capture_pct = (pers_in_top30 / total_pers) * 100.0 if total_pers > 0 else 0.0

    qini = compute_qini_curve(y_test, w_test, scores)
    qini_coeff = (
        qini["qini_above_random"] / oracle_qini_above_random
        if oracle_qini_above_random > 1e-9
        else 0.0
    )

    cate_rmse = None
    dog_negative_cate_pct = None
    if is_cate_estimator:
        cate_rmse = round(float(np.sqrt(np.mean((scores - true_cate_test) ** 2))), 4)
        dog_negative_cate_pct = round(
            float(np.mean(scores[is_dog] < 0.0) * 100.0) if total_dogs > 0 else 0.0,
            2,
        )

    return {
        "auuc": round(float(qini["auuc"]), 5),
        "qini_coefficient": round(float(qini_coeff), 4),
        "qini_above_random": round(float(qini["qini_above_random"]), 2),
        "top30_incremental_lift_pp": round(float(top30_lift_pp), 2),
        "top30_incremental_conversions": round(float(top30_inc_conversions), 1),
        "top30_incremental_net_profit_usd": round(float(top30_net_profit), 2),
        "sleeping_dog_avoidance_pct": round(float(dog_avoidance_rate_pct), 2),
        "persuadable_capture_pct": round(float(persuadable_capture_pct), 2),
        "sleeping_dog_negative_cate_pct": dog_negative_cate_pct,
        "cate_rmse": cate_rmse,
        "curve_points": qini["curve_points"],
    }


def run_uplift_benchmark(
    df: pd.DataFrame,
    test_size: float = 0.35,
    seed: int = 42,
    value_per_conversion: float = 100.0,
    campaign_cost_per_user: float = 4.0,
) -> dict[str, Any]:
    """Train and evaluate Random, Naive Outcome, T-Learner, and DR-Learner on a held-out split."""
    strata = (df["treatment"].to_numpy() * 2 + df["converted"].to_numpy()).astype(np.int64)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=strata,
    )

    X_train = train_df[UPLIFT_FEATURE_COLUMNS].reset_index(drop=True)
    w_train = train_df["treatment"].to_numpy(dtype=np.int64)
    y_train = train_df["converted"].to_numpy(dtype=np.int64)

    X_test = test_df[UPLIFT_FEATURE_COLUMNS].reset_index(drop=True)
    w_test = test_df["treatment"].to_numpy(dtype=np.int64)
    y_test = test_df["converted"].to_numpy(dtype=np.int64)
    personas_test = test_df["persona"].to_numpy()
    true_cate_test = test_df["true_cate"].to_numpy(dtype=np.float64)

    # Fit models strictly on train_df observables
    naive_model = NaiveOutcomeModel(seed=seed).fit(X_train, y_train)
    t_learner = TLearner(seed=seed).fit(X_train, w_train, y_train)
    dr_learner = DRLearner(n_splits=5, seed=seed).fit(X_train, w_train, y_train)

    rng = np.random.default_rng(seed)
    score_map = {
        "random": ("Random Targeting", rng.random(len(test_df)), False),
        "naive_outcome": ("Naive Outcome / Propensity (LightGBM)", naive_model.predict_score(X_test), False),
        "t_learner": ("T-Learner (LightGBM)", t_learner.predict_cate(X_test), True),
        "dr_learner": ("DR-Learner (AIPW + LightGBM Cross-Fit)", dr_learner.predict_cate(X_test), True),
    }

    # Oracle Qini denominator using ground-truth CATE on test set
    oracle_qini = compute_qini_curve(y_test, w_test, true_cate_test)
    oracle_qini_above_random = float(oracle_qini["qini_above_random"])

    models_out: list[dict[str, Any]] = []
    qini_curves: dict[str, list[dict[str, Any]]] = {}

    for key, (label, scores, is_cate) in score_map.items():
        metrics = evaluate_targeting_strategy(
            y_test=y_test,
            w_test=w_test,
            scores=scores,
            personas_test=personas_test,
            true_cate_test=true_cate_test,
            oracle_qini_above_random=oracle_qini_above_random,
            is_cate_estimator=is_cate,
            top_k_fraction=0.30,
            value_per_conversion=value_per_conversion,
            campaign_cost_per_user=campaign_cost_per_user,
        )
        curve = metrics.pop("curve_points")
        qini_curves[key] = curve
        models_out.append({"model": key, "label": label, **metrics})

    # Also include Oracle curve for reference ceiling
    qini_curves["oracle"] = oracle_qini["curve_points"]

    # Persona-level CATE recovery breakdown on held-out test set
    t_preds = score_map["t_learner"][1]
    dr_preds = score_map["dr_learner"][1]
    naive_preds = score_map["naive_outcome"][1]

    top_k = max(1, int(round(len(test_df) * 0.30)))
    top30_naive = set(np.argsort(-naive_preds, kind="mergesort")[:top_k].tolist())
    top30_dr = set(np.argsort(-dr_preds, kind="mergesort")[:top_k].tolist())

    persona_breakdown: list[dict[str, Any]] = []
    for persona in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        idx = np.where(personas_test == persona)[0]
        w_p = w_test[idx]
        y_p = y_test[idx]
        obs_ate = float(np.mean(y_p[w_p == 1]) - np.mean(y_p[w_p == 0]))
        naive_share = float(np.mean([i in top30_naive for i in idx]) * 100.0)
        dr_share = float(np.mean([i in top30_dr for i in idx]) * 100.0)
        persona_breakdown.append(
            {
                "persona": persona,
                "test_users": int(len(idx)),
                "true_cate_pp": round(float(np.mean(true_cate_test[idx]) * 100.0), 2),
                "observed_ate_pp": round(obs_ate * 100.0, 2),
                "t_learner_pred_cate_pp": round(float(np.mean(t_preds[idx]) * 100.0), 2),
                "dr_learner_pred_cate_pp": round(float(np.mean(dr_preds[idx]) * 100.0), 2),
                "naive_pred_conv_pct": round(float(np.mean(naive_preds[idx]) * 100.0), 2),
                "targeted_in_top30_naive_pct": round(naive_share, 1),
                "targeted_in_top30_dr_pct": round(dr_share, 1),
            }
        )

    # DuckDB cohort summary
    warehouse = ExperimentWarehouse()
    try:
        warehouse.register_uplift_dataset(df)
        duckdb_persona_sql = warehouse.uplift_persona_summary()
    finally:
        warehouse.close()

    return {
        "dataset": {
            "total_users": int(len(df)),
            "train_users": int(len(train_df)),
            "test_users": int(len(test_df)),
            "value_per_conversion_usd": value_per_conversion,
            "campaign_cost_per_user_usd": campaign_cost_per_user,
            "overall_test_ate_pp": round(
                float((np.mean(y_test[w_test == 1]) - np.mean(y_test[w_test == 0])) * 100.0), 2
            ),
        },
        "models": models_out,
        "qini_curves": qini_curves,
        "persona_breakdown": persona_breakdown,
        "duckdb_persona_summary": duckdb_persona_sql,
    }
