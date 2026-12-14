"""Solución de referencia (Práctica 1): Partición temporal estricta y Pipeline sin fuga."""

from __future__ import annotations

import pandas as pd

from fp_ud_ml.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL
from fp_ud_ml.labs import build_clean_pipeline, classification_summary, make_temporal_splits


def resolver_practica_1(df: pd.DataFrame, seed: int = 2026) -> dict:
    """Elimina la variable post-evento, divide por meses y encapsula el preprocesado en Pipeline."""
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    splits = make_temporal_splits(df)

    pipe = build_clean_pipeline(seed=seed)
    pipe.fit(splits.train[feature_columns], splits.train[TARGET_COL])

    val_prob = pipe.predict_proba(splits.val[feature_columns])[:, 1]
    test_prob = pipe.predict_proba(splits.test[feature_columns])[:, 1]

    return {
        "pipeline": pipe,
        "feature_columns": feature_columns,
        "train_df": splits.train,
        "val_df": splits.val,
        "test_df": splits.test,
        "val_metrics": classification_summary(splits.val[TARGET_COL].to_numpy(), val_prob),
        "test_metrics": classification_summary(splits.test[TARGET_COL].to_numpy(), test_prob),
    }
