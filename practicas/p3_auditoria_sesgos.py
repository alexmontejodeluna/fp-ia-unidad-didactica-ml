"""Práctica 3 (Plantilla del alumno): Auditoría de disparidad por subgrupos.

Completa los TODO para desagregar métricas por `zona_geografica` y evaluar mitigación.
"""

from __future__ import annotations

import pandas as pd

from fp_ud_ml.dataset import GROUP_COL


def resolver_practica_3(
    df: pd.DataFrame,
    seed: int = 2026,
    cost_fn: float = 900.0,
    cost_fp: float = 120.0,
) -> dict:
    """Plantilla incompleta: aún no audita ni mitiga las disparidades entre subgrupos."""
    # TODO: Entrena el Pipeline limpio en train, toma el umbral calibrado por costes,
    # evalúa TPR, FPR y FNR por subgrupo de GROUP_COL en test futuro y calibra un ajuste
    # de igualdad de oportunidades (Equal Opportunity) en validación.
    _ = (df, seed, cost_fn, cost_fp, GROUP_COL)
    return {
        "global_audit": {"groups": {}},
        "mitigated_audit": {"groups": {}},
        "tpr_gap_before": 1.0,
        "tpr_gap_after": 1.0,
    }
