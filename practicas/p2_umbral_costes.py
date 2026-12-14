"""Práctica 2 (Plantilla del alumno): Calibración del umbral con matriz de costes.

Completa los TODO para seleccionar el umbral óptimo en validación (nunca en test).
"""

from __future__ import annotations

import pandas as pd

from fp_ud_ml.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL
from fp_ud_ml.labs import build_clean_pipeline, evaluate_cost_policy, make_temporal_splits


def resolver_practica_2(
    df: pd.DataFrame,
    seed: int = 2026,
    cost_fn: float = 900.0,
    cost_fp: float = 120.0,
) -> dict:
    """Versión inicial sin calibración de umbral (usa 0.50 por defecto)."""
    splits = make_temporal_splits(df)
    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pipe = build_clean_pipeline(seed=seed)
    pipe.fit(splits.train[clean_cols], splits.train[TARGET_COL])

    val_prob = pipe.predict_proba(splits.val[clean_cols])[:, 1]
    val_y = splits.val[TARGET_COL].to_numpy()
    test_prob = pipe.predict_proba(splits.test[clean_cols])[:, 1]
    test_y = splits.test[TARGET_COL].to_numpy()

    # TODO: Recorre una rejilla de umbrales sobre (val_y, val_prob) y quédate con el que
    # minimice el coste total esperado (FN * cost_fn + FP * cost_fp) SIN mirar test_y.
    threshold_selected = 0.50
    val_cost_eur = evaluate_cost_policy(val_y, val_prob, threshold_selected, cost_fn=cost_fn, cost_fp=cost_fp)[
        "total_cost_eur"
    ]

    default_res = evaluate_cost_policy(test_y, test_prob, 0.50, cost_fn=cost_fn, cost_fp=cost_fp)
    test_res = evaluate_cost_policy(test_y, test_prob, threshold_selected, cost_fn=cost_fn, cost_fp=cost_fp)

    return {
        "threshold_selected": threshold_selected,
        "val_cost_eur": val_cost_eur,
        "test_metrics": test_res,
        "default_test_cost_eur": default_res["total_cost_eur"],
    }
