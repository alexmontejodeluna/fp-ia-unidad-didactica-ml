"""Verificador automático de prácticas y evaluación técnica según la rúbrica del Módulo 5072."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from sklearn.pipeline import Pipeline

from .dataset import LEAKY_POST_EVENT_FEATURE, TIME_COL, generate_synthetic_sme_dataset


def _load_module(module_path: Path, alias: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No se puede cargar el módulo: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_target_directory(target_dir: str | Path, rubric_path: str | Path | None = None) -> dict[str, Any]:
    """Ejecuta las comprobaciones deterministas sobre `practicas/` o `soluciones/`."""
    target = Path(target_dir)
    df = generate_synthetic_sme_dataset(seed=2026)

    checks: list[dict[str, Any]] = []

    # --- Práctica 1 ---
    p1_path = target / "p1_fuga_datos.py"
    p1_ok = False
    p1_details = ""
    try:
        m1 = _load_module(p1_path, f"p1_{target.name}")
        res1 = m1.resolver_practica_1(df.copy(), seed=2026)
        feat_cols = list(res1["feature_columns"])
        no_leaky_col = LEAKY_POST_EVENT_FEATURE not in feat_cols
        tr_df, va_df, te_df = res1["train_df"], res1["val_df"], res1["test_df"]
        temporal_ok = (
            int(tr_df[TIME_COL].max()) < int(va_df[TIME_COL].min())
            and int(va_df[TIME_COL].max()) < int(te_df[TIME_COL].min())
        )
        is_pipe = isinstance(res1["pipeline"], Pipeline)
        metrics_ok = (
            float(res1["test_metrics"]["pr_auc"]) >= 0.45
            and float(res1["test_metrics"]["roc_auc"]) >= 0.72
        )
        p1_ok = bool(no_leaky_col and temporal_ok and is_pipe and metrics_ok)
        p1_details = (
            f"sin_columna_post_evento={no_leaky_col}, temporal={temporal_ok}, "
            f"pipeline={is_pipe}, test_pr_auc={res1['test_metrics']['pr_auc']}"
        )
    except Exception as exc:
        p1_details = f"Error: {exc}"
    checks.append({"practica": "P1_fuga_datos", "ra_ce": "5072.RA3.b,c,d,g", "passed": p1_ok, "details": p1_details})

    # --- Práctica 2 ---
    p2_path = target / "p2_umbral_costes.py"
    p2_ok = False
    p2_details = ""
    try:
        m2 = _load_module(p2_path, f"p2_{target.name}")
        res2 = m2.resolver_practica_2(df.copy(), seed=2026, cost_fn=900.0, cost_fp=120.0)
        t_sel = float(res2["threshold_selected"])
        cost_opt = float(res2["test_metrics"]["total_cost_eur"])
        cost_def = float(res2["default_test_cost_eur"])
        threshold_ok = (0.05 <= t_sel <= 0.35) and abs(t_sel - 0.50) > 1e-6
        cost_ok = cost_opt < cost_def * 0.85
        p2_ok = bool(threshold_ok and cost_ok)
        p2_details = f"umbral={t_sel}, coste_opt={cost_opt:.2f} EUR vs defecto={cost_def:.2f} EUR"
    except Exception as exc:
        p2_details = f"Error: {exc}"
    checks.append({"practica": "P2_umbral_costes", "ra_ce": "5072.RA3.e,h", "passed": p2_ok, "details": p2_details})

    # --- Práctica 3 ---
    p3_path = target / "p3_auditoria_sesgos.py"
    p3_ok = False
    p3_details = ""
    try:
        m3 = _load_module(p3_path, f"p3_{target.name}")
        res3 = m3.resolver_practica_3(df.copy(), seed=2026, cost_fn=900.0, cost_fp=120.0)
        g_audit = res3["global_audit"]["groups"]
        has_both = {"A_metropolitana", "B_rural_industrial"}.issubset(set(g_audit.keys()))
        gap_before = float(res3["tpr_gap_before"])
        gap_after = float(res3["tpr_gap_after"])
        mitigation_ok = gap_after <= gap_before
        p3_ok = bool(has_both and mitigation_ok)
        p3_details = f"grupos={sorted(g_audit.keys())}, gap_TPR={gap_before:.4f} -> {gap_after:.4f}"
    except Exception as exc:
        p3_details = f"Error: {exc}"
    checks.append({"practica": "P3_auditoria_sesgos", "ra_ce": "5071.RA6.f", "passed": p3_ok, "details": p3_details})

    rubric_summary = None
    if rubric_path is not None and Path(rubric_path).exists():
        rubric = json.loads(Path(rubric_path).read_text(encoding="utf-8"))
        max_pts = sum(c["peso_puntos"] for c in rubric["criterios"])
        rubric_summary = {"criterios_count": len(rubric["criterios"]), "escala_total": max_pts}

    all_passed = all(c["passed"] for c in checks)
    return {
        "target": str(target),
        "all_passed": all_passed,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
        "rubric": rubric_summary,
    }
