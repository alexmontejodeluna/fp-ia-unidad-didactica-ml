"""Verifica la rúbrica oficial BOE, la CLI y la reproducibilidad de results/metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

from fp_ud_ml.cli import main as cli_main
from fp_ud_ml.labs import run_all_benchmarks

ROOT = Path(__file__).resolve().parents[1]


def test_rubric_sums_to_ten_and_maps_boe_codes() -> None:
    rubric = json.loads((ROOT / "rubrics" / "rubrica_ud_5072.json").read_text(encoding="utf-8"))
    total_weight = sum(c["peso_puntos"] for c in rubric["criterios"])
    assert abs(total_weight - 10.0) < 1e-9
    all_codes = {code for c in rubric["criterios"] for code in c["ra_ce_boe"]}
    assert "5072.RA3.b" in all_codes
    assert "5072.RA3.g" in all_codes
    assert "5072.RA6.a" in all_codes
    assert "5071.RA6.f" in all_codes


def test_saved_metrics_match_fresh_execution() -> None:
    saved = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    fresh = run_all_benchmarks(seed=2026)
    assert saved == fresh


def test_cli_check_exit_codes() -> None:
    assert cli_main(["check", "--target", str(ROOT / "soluciones"), "--rubric", str(ROOT / "rubrics" / "rubrica_ud_5072.json")]) == 0
    assert cli_main(["check", "--target", str(ROOT / "practicas")]) == 1
