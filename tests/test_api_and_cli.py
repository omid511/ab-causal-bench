"""Integration tests for FastAPI endpoints, static workbench UI, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from ab_causal_bench.api import app
from ab_causal_bench.cli import main as cli_main

client = TestClient(app)


def test_health_and_ui_index() -> None:
    res_h = client.get("/health")
    assert res_h.status_code == 200
    body = res_h.json()
    assert body["status"] == "ok"
    assert body["service"] == "ab-causal-bench"

    res_ui = client.get("/")
    assert res_ui.status_code == 200
    assert "AB Causal Bench" in res_ui.text
    assert 'id="qiniSvg"' in res_ui.text
    assert 'id="peekingSvg"' in res_ui.text


def test_api_readout_scenarios() -> None:
    r_ok = client.get("/api/readout", params={"scenario": "pricing_onboarding", "n_users": 12000})
    assert r_ok.status_code == 200
    d_ok = r_ok.json()
    assert d_ok["srm"]["status"] == "PASS"
    assert d_ok["decision"] == "SHIP"
    assert d_ok["primary_metric"]["cuped_pooled"]["empirical_var_reduction_pct"] > 50.0

    r_srm = client.get("/api/readout", params={"scenario": "srm_broken", "n_users": 12000})
    assert r_srm.status_code == 200
    assert r_srm.json()["srm"]["srm_detected"] is True
    assert r_srm.json()["decision"] == "BLOCK"

    r_guard = client.get("/api/readout", params={"scenario": "guardrail_regression", "n_users": 12000})
    assert r_guard.status_code == 200
    assert r_guard.json()["decision"] == "BLOCK"


def test_api_peeking_audit() -> None:
    res = client.get("/api/peeking-audit", params={"n_experiments": 200, "n_looks": 10})
    assert res.status_code == 200
    data = res.json()
    assert data["n_experiments"] == 200
    assert len(data["strategies"]) == 5
    assert len(data["cumulative_fp_by_look"]["looks"]) == 10


def test_api_uplift_and_power() -> None:
    res_u = client.get("/api/uplift", params={"n_users": 4000})
    assert res_u.status_code == 200
    du = res_u.json()
    assert len(du["models"]) == 4
    assert "dr_learner" in du["qini_curves"]
    assert len(du["persona_breakdown"]) == 4

    res_p_get = client.get(
        "/api/power",
        params={"baseline_mean": 62.0, "baseline_std": 44.0, "mde_relative_pct": 3.0, "cuped_r": 0.76},
    )
    assert res_p_get.status_code == 200
    assert res_p_get.json()["cuped"]["n_per_arm"] < res_p_get.json()["standard"]["n_per_arm"]

    res_p_post = client.post(
        "/api/power",
        json={"baseline_mean": 62.0, "baseline_std": 44.0, "mde_relative_pct": 3.0, "cuped_r": 0.76},
    )
    assert res_p_post.status_code == 200
    assert res_p_post.json()["cuped"]["sample_savings_pct"] > 50.0


def test_cli_readout_and_eval_smoke(tmp_path: Path, capsys) -> None:
    cli_main(["readout", "--scenario", "pricing_onboarding", "--n-users", "4000", "--json"])
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["srm"]["status"] == "PASS"

    eval_out = tmp_path / "smoke_results.json"
    cli_main(["eval", "--smoke", "--output", str(eval_out)])
    assert eval_out.exists()
    smoke_data = json.loads(eval_out.read_text(encoding="utf-8"))
    assert "ab_pricing_onboarding" in smoke_data
    assert "peeking_audit" in smoke_data
    assert "uplift_benchmark" in smoke_data
