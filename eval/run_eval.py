"""Reproducible evaluation harness for AB Causal Bench.

Runs:
  1. Pricing & Onboarding A/B + SRM + CUPED + Guardrails benchmark (12,000 users)
  2. Broken Randomization SRM invalidation test (52.5/47.5 split)
  3. 500-run Null A/A Sequential Peeking Audit across 10 interim looks
  4. Holdout Causal Uplift / CATE benchmark (15,000 users, 35% holdout test split)

Writes all verified metrics to `eval/results.json` (or `--output`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ab_causal_bench.cli import run_full_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AB Causal Bench evaluation suite.")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).parent / "results.json"),
        help="Destination path for JSON evaluation metrics.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast reduced-size evaluation for CI smoke testing.",
    )
    args = parser.parse_args()

    n_ab = 3_000 if args.smoke else 12_000
    n_peek = 100 if args.smoke else 500
    n_uplift = 4_000 if args.smoke else 15_000

    results = run_full_evaluation(
        n_ab_users=n_ab,
        n_peeking_runs=n_peek,
        n_looks=10,
        n_uplift_users=n_uplift,
        seed=args.seed,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Concise terminal summary
    ab = results["ab_pricing_onboarding"]
    c = ab["primary_metric"]["cuped_pooled"]
    srm_broken = results["ab_srm_broken"]
    peek = results["peeking_audit"]
    uplift = results["uplift_benchmark"]

    print(f"[eval] Saved verified metrics -> {out_path}")
    print(
        f"[A/B ] Decision={ab['decision']} | SRM={ab['srm']['status']} | "
        f"Raw p={c['unadjusted']['p_value']:.4f} -> CUPED p={c['adjusted']['p_value']:.4f} | "
        f"VarRed={c['empirical_var_reduction_pct']:.2f}% | ESS={c['effective_sample_size_multiplier']:.2f}x"
    )
    print(
        f"[SRM ] Broken 52.5/47.5 -> Decision={srm_broken['decision']} | "
        f"chi2={srm_broken['srm']['chi2_stat']} | p={srm_broken['srm']['p_value']:.2e}"
    )
    naive_fp = next(s for s in peek["strategies"] if s["strategy"] == "naive_peeking")[
        "empirical_type1_error_pct"
    ]
    obf_fp = next(s for s in peek["strategies"] if s["strategy"] == "obrien_fleming_spending")[
        "empirical_type1_error_pct"
    ]
    print(f"[Peek] Naive FP={naive_fp:.2f}% vs O'Brien-Fleming FP={obf_fp:.2f}%")
    for m in uplift["models"]:
        print(
            f"[Upl ] {m['model']:13s} | Qini={m['qini_coefficient']:+.4f} | AUUC={m['auuc']:+.5f} | "
            f"Top30 Lift={m['top30_incremental_lift_pp']:+.2f}pp | "
            f"Profit=${m['top30_incremental_net_profit_usd']:+,.2f} | "
            f"DogAvoid={m['sleeping_dog_avoidance_pct']:.1f}%"
        )


if __name__ == "__main__":
    main()
