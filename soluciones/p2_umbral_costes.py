"""Solución de referencia (Práctica 2): Calibración de umbral por coste esperado en validación."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fp_ud_ml.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL
from fp_ud_ml.labs import build_clean_pipeline, evaluate_cost_policy, make_temporal_splits


def resolver_practica_2(
    df: pd.DataFrame,
    seed: int = 2026,
    cost_fn: float = 900.0,
    cost_fp: float = 120.0,
) -> dict:
    """Selecciona el umbral óptimo en validación M15-M18 y lo evalúa congelado en M19-M24."""
    splits = make_temporal_splits(df)
    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pipe = build_clean_pipeline(seed=seed)
    pipe.fit(splits.train[clean_cols], splits.train[TARGET_COL])

    val_prob = pipe.predict_proba(splits.val[clean_cols])[:, 1]
    val_y = splits.val[TARGET_COL].to_numpy()
    test_prob = pipe.predict_proba(splits.test[clean_cols])[:, 1]
    test_y = splits.test[TARGET_COL].to_numpy()

    best_t = 0.50
    best_val_cost = float("inf")
    for t in np.round(np.linspace(0.05, 0.85, 81), 3):
        val_eval = evaluate_cost_policy(val_y, val_prob, float(t), cost_fn=cost_fn, cost_fp=cost_fp)
        if val_eval["total_cost_eur"] < best_val_cost:
            best_val_cost = val_eval["total_cost_eur"]
            best_t = float(t)

    default_res = evaluate_cost_policy(test_y, test_prob, 0.50, cost_fn=cost_fn, cost_fp=cost_fp)
    test_res = evaluate_cost_policy(test_y, test_prob, best_t, cost_fn=cost_fn, cost_fp=cost_fp)

    return {
        "threshold_selected": best_t,
        "val_cost_eur": best_val_cost,
        "test_metrics": test_res,
        "default_test_cost_eur": default_res["total_cost_eur"],
    }
