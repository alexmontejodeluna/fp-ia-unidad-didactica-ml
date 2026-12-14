"""Práctica 1 (Plantilla del alumno): Detección y corrección de fuga de datos.

Completa los pasos marcados con TODO para superar la verificación automática.
"""

from __future__ import annotations

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from fp_ud_ml.dataset import CATEGORICAL_FEATURES, LEAKY_POST_EVENT_FEATURE, NUMERIC_FEATURES, TARGET_COL
from fp_ud_ml.labs import classification_summary


def resolver_practica_1(df: pd.DataFrame, seed: int = 2026) -> dict:
    """Versión inicial con errores intencionados para diagnosticar en clase."""
    # TODO 1: Excluye la columna post-evento LEAKY_POST_EVENT_FEATURE (solo existe tras el impago).
    feature_columns = NUMERIC_FEATURES + [LEAKY_POST_EVENT_FEATURE] + CATEGORICAL_FEATURES

    # TODO 2: Sustituye el split aleatorio por una partición temporal estricta:
    # train_df: mes <= 14 | val_df: 15 <= mes <= 18 | test_df: mes >= 19.
    train_df, temp_df = train_test_split(df, test_size=0.40, random_state=seed, stratify=df[TARGET_COL])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, stratify=temp_df[TARGET_COL])

    # TODO 3: Encapsula el imputer, escalado y codificación en un sklearn.pipeline.Pipeline
    # ajustado exclusivamente sobre train_df (nunca sobre todo el dataset).
    X_all = pd.get_dummies(df[feature_columns], columns=CATEGORICAL_FEATURES)
    scaler = StandardScaler()
    imputer = SimpleImputer(strategy="median")
    scaler.fit_transform(imputer.fit_transform(X_all))

    X_tr = pd.get_dummies(train_df[feature_columns], columns=CATEGORICAL_FEATURES)
    X_va = pd.get_dummies(val_df[feature_columns], columns=CATEGORICAL_FEATURES).reindex(columns=X_tr.columns, fill_value=0)
    X_te = pd.get_dummies(test_df[feature_columns], columns=CATEGORICAL_FEATURES).reindex(columns=X_tr.columns, fill_value=0)

    imp = SimpleImputer(strategy="median").fit(X_tr)
    clf = LogisticRegression(max_iter=1000, random_state=seed).fit(imp.transform(X_tr), train_df[TARGET_COL])

    val_prob = clf.predict_proba(imp.transform(X_va))[:, 1]
    test_prob = clf.predict_proba(imp.transform(X_te))[:, 1]

    return {
        "pipeline": clf,
        "feature_columns": feature_columns,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "val_metrics": classification_summary(val_df[TARGET_COL].to_numpy(), val_prob),
        "test_metrics": classification_summary(test_df[TARGET_COL].to_numpy(), test_prob),
    }
