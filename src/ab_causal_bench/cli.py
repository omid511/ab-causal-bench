"""CLI entrypoints for AB Causal Bench (`ab-causal-bench eval`, `ab-causal-bench readout`, `ab-causal-bench serve`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import uvicorn

from ab_causal_bench.ab_engine import analyze_ab_experiment, run_peeking_audit
from ab_causal_bench.simulator import (
    generate_aa_peeking_streams,
    generate_ab_experiment,
    generate_srm_experiment,
    generate_uplift_dataset,
)
from ab_causal_bench.uplift import run_uplift_benchmark


def run_full_evaluation(
    n_ab_users: int = 12_000,
    n_peeking_runs: int = 500,
    n_looks: int = 10,
    n_uplift_users: int = 15_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the complete reproducible A/B + SRM + CUPED + Peeking + Uplift benchmark."""
    ab_df = generate_ab_experiment(n_users=n_ab_users, seed=seed, scenario="pricing_onboarding")
    ab_readout = analyze_ab_experiment(ab_df, experiment_name="Pricing & Onboarding Redesign")

    srm_df = generate_srm_experiment(n_users=n_ab_users, treatment_share=0.525, seed=seed)
    srm_readout = analyze_ab_experiment(srm_df, experiment_name="Broken Randomization (SRM 52.5/47.5)")

    peeking_sim = generate_aa_peeking_streams(
        n_experiments=n_peeking_runs,
        n_looks=n_looks,
        seed=seed,
    )
    peeking_audit = run_peeking_audit(peeking_sim, alpha=0.05)

    uplift_df = generate_uplift_dataset(n_users=n_uplift_users, seed=seed)
    uplift_bench = run_uplift_benchmark(uplift_df, seed=seed)

    return {
        "seed": seed,
        "ab_pricing_onboarding": ab_readout,
        "ab_srm_broken": {
            "experiment_name": srm_readout["experiment_name"],
            "decision": srm_readout["decision"],
            "decision_rationale": srm_readout["decision_rationale"],
            "srm": srm_readout["srm"],
        },
        "peeking_audit": peeking_audit,
        "uplift_benchmark": uplift_bench,
    }


def _cmd_readout(args: argparse.Namespace) -> None:
    if args.scenario == "srm_broken":
        df = generate_srm_experiment(n_users=args.n_users, treatment_share=0.525, seed=args.seed)
        res = analyze_ab_experiment(df, experiment_name="Broken Randomization (SRM 52.5/47.5)")
    else:
        df = generate_ab_experiment(n_users=args.n_users, seed=args.seed, scenario=args.scenario)
        res = analyze_ab_experiment(df, experiment_name=f"Experiment ({args.scenario})")

    if args.json:
        print(json.dumps(res, indent=2))
        return

    c = res["primary_metric"]["cuped_pooled"]
    srm = res["srm"]
    print(f"=== {res['experiment_name']} ===")
    print(f"Decision : {res['decision']}")
    print(f"Rationale: {res['decision_rationale']}")
    print(
        f"SRM Check: {srm['status']} (Treatment={srm['observed_treatment_share']*100:.2f}%, "
        f"chi2={srm['chi2_stat']}, p={srm['p_value']:.3e})"
    )
    print(
        f"Raw Welch: lift={c['unadjusted']['rel_lift_pct']:+.2f}%, "
        f"SE={c['unadjusted']['se']:.4f}, p={c['unadjusted']['p_value']:.4f}"
    )
    print(
        f"CUPED    : lift={c['adjusted']['rel_lift_pct']:+.2f}%, "
        f"SE={c['adjusted']['se']:.4f}, p={c['adjusted']['p_value']:.4f} "
        f"(VarRed={c['empirical_var_reduction_pct']:.1f}%, ESS={c['effective_sample_size_multiplier']:.2f}x)"
    )


def _cmd_eval(args: argparse.Namespace) -> None:
    n_ab = 3_000 if args.smoke else 12_000
    n_peek = 100 if args.smoke else 500
    n_up = 4_000 if args.smoke else 15_000
    results = run_full_evaluation(
        n_ab_users=n_ab,
        n_peeking_runs=n_peek,
        n_looks=10,
        n_uplift_users=n_up,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation results to {out_path}")


def _cmd_serve(args: argparse.Namespace) -> None:
    uvicorn.run("ab_causal_bench.api:app", host=args.host, port=args.port, reload=args.reload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ab-causal-bench",
        description="AB Causal Bench — A/B Testing, CUPED & Uplift Workbench CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_readout = sub.add_parser("readout", help="Run A/B readout with SRM, CUPED & Guardrails")
    p_readout.add_argument(
        "--scenario",
        choices=["pricing_onboarding", "srm_broken", "guardrail_regression"],
        default="pricing_onboarding",
    )
    p_readout.add_argument("--n-users", type=int, default=12_000)
    p_readout.add_argument("--seed", type=int, default=42)
    p_readout.add_argument("--json", action="store_true", help="Output raw JSON")
    p_readout.set_defaults(func=_cmd_readout)

    p_eval = sub.add_parser("eval", help="Run complete reproducible evaluation suite")
    p_eval.add_argument("--output", default="eval/results.json")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--smoke", action="store_true", help="Fast smoke run for CI")
    p_eval.set_defaults(func=_cmd_eval)

    p_serve = sub.add_parser("serve", help="Launch FastAPI & interactive workbench UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
