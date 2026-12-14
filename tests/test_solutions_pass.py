"""Verifica que las soluciones de referencia superan todos los contratos de evaluación."""

from __future__ import annotations

from pathlib import Path

from fp_ud_ml.dataset import generate_synthetic_sme_dataset
from fp_ud_ml.grader import check_target_directory
from fp_ud_ml.labs import run_all_benchmarks

ROOT = Path(__file__).resolve().parents[1]


def test_solutions_pass_all_contracts() -> None:
    report = check_target_directory(ROOT / "soluciones", rubric_path=ROOT / "rubrics" / "rubrica_ud_5072.json")
    assert report["all_passed"] is True, report["checks"]
    assert report["passed_count"] == 3


def test_leakage_collapse_and_cost_savings_are_real() -> None:
    df = generate_synthetic_sme_dataset(seed=2026)
    assert len(df) == 2400
    metrics = run_all_benchmarks(seed=2026)
    l1 = metrics["lab1_leakage"]
    assert l1["broken_apparent"]["pr_auc"] > l1["broken_deployed_future"]["pr_auc"] + 0.30
    assert l1["clean_pipeline_future"]["pr_auc"] > l1["broken_deployed_future"]["pr_auc"]

    l2 = metrics["lab2_cost_threshold"]
    assert l2["cost_calibrated_val_future"]["total_cost_eur"] < l2["default_050_future"]["total_cost_eur"]
    assert l2["savings_vs_default_pct"] > 15.0
