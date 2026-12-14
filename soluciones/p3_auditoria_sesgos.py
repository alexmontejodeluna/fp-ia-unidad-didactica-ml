"""Solución de referencia (Práctica 3): Auditoría de disparidad por subgrupo y mitigación."""

from __future__ import annotations

import pandas as pd

from fp_ud_ml.labs import run_lab3_bias_audit


def resolver_practica_3(
    df: pd.DataFrame,
    seed: int = 2026,
    cost_fn: float = 900.0,
    cost_fp: float = 120.0,
) -> dict:
    """Evalúa disparidades de TPR/FPR por zona geográfica y aplica calibración en validación."""
    audit = run_lab3_bias_audit(df, seed=seed, cost_fn=cost_fn, cost_fp=cost_fp)
    global_audit = audit["global_threshold_audit_future"]
    mitigated_audit = audit["equal_opportunity_mitigated_future"]
    return {
        "global_audit": global_audit,
        "mitigated_audit": mitigated_audit,
        "tpr_gap_before": float(global_audit["equal_opportunity_tpr_gap"]),
        "tpr_gap_after": float(mitigated_audit["equal_opportunity_tpr_gap"]),
    }
