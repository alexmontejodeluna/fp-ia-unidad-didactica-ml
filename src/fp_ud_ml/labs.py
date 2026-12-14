"""Implementaciones de referencia y cálculo de métricas para las 3 prácticas de la UD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import (
    CATEGORICAL_FEATURES,
    GROUP_COL,
    LEAKY_POST_EVENT_FEATURE,
    NUMERIC_FEATURES,
    TARGET_COL,
    TIME_COL,
    generate_synthetic_sme_dataset,
)

COST_FN_EUR = 900.0
COST_FP_EUR = 120.0


@dataclass(frozen=True)
class TemporalSplits:
    """Partición temporal estricta sin fuga de futuro."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def make_temporal_splits(df: pd.DataFrame) -> TemporalSplits:
    """Divide el conjunto en M1-M14 (train), M15-M18 (val) y M19-M24 (test futuro)."""
    train = df[df[TIME_COL] <= 14].copy()
    val = df[(df[TIME_COL] >= 15) & (df[TIME_COL] <= 18)].copy()
    test = df[df[TIME_COL] >= 19].copy()
    return TemporalSplits(train=train, val=val, test=test)


def build_clean_pipeline(seed: int = 2026) -> Pipeline:
    """Construye un Pipeline sklearn encapsulado sin fuga de preprocesado."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", drop=None)),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", pre),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )


def classification_summary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Calcula métricas probabilísticas y de clasificación binaria para desbalanceo."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def run_lab1_leakage(df: pd.DataFrame, seed: int = 2026) -> dict[str, Any]:
    """Práctica 1: compara flujo roto (fuga temporal + preprocesado + post-evento) vs Pipeline limpio."""
    splits = make_temporal_splits(df)
    feature_cols_leaky = NUMERIC_FEATURES + [LEAKY_POST_EVENT_FEATURE] + CATEGORICAL_FEATURES

    # 1) Flujo roto típico: imputa/escala sobre TODO el dataset, mezcla meses y usa variable post-evento
    df_broken = df[feature_cols_leaky].copy()
    df_broken_enc = pd.get_dummies(df_broken, columns=CATEGORICAL_FEATURES, drop_first=False)
    imp_all = SimpleImputer(strategy="median")
    scaler_all = StandardScaler()
    X_all_scaled = scaler_all.fit_transform(imp_all.fit_transform(df_broken_enc))
    y_all = df[TARGET_COL].to_numpy()

    X_tr_b, X_te_b, y_tr_b, y_te_b = train_test_split(
        X_all_scaled, y_all, test_size=0.25, random_state=seed, stratify=y_all
    )
    clf_broken = LogisticRegression(max_iter=1000, random_state=seed)
    clf_broken.fit(X_tr_b, y_tr_b)
    prob_broken_apparent = clf_broken.predict_proba(X_te_b)[:, 1]

    # Despliegue real de ese modelo roto en meses futuros M19-M24 al emitir la factura (sin dato post-evento: = 0)
    df_future_deploy = splits.test[feature_cols_leaky].copy()
    df_future_deploy[LEAKY_POST_EVENT_FEATURE] = 0.0
    df_future_enc = pd.get_dummies(df_future_deploy, columns=CATEGORICAL_FEATURES, drop_first=False)
    df_future_enc = df_future_enc.reindex(columns=df_broken_enc.columns, fill_value=0)
    X_future_broken = scaler_all.transform(imp_all.transform(df_future_enc))
    prob_broken_future = clf_broken.predict_proba(X_future_broken)[:, 1]
    y_future = splits.test[TARGET_COL].to_numpy()

    # 2) Flujo intermedio: quita la columna post-evento y usa split temporal, pero imputa/escala antes de dividir
    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    df_mid_enc = pd.get_dummies(df[clean_cols].copy(), columns=CATEGORICAL_FEATURES, drop_first=False)
    imp_mid = SimpleImputer(strategy="median")
    scaler_mid = StandardScaler()
    X_mid_all = scaler_mid.fit_transform(imp_mid.fit_transform(df_mid_enc))
    train_mask = (df[TIME_COL] <= 14).to_numpy()
    val_mask = ((df[TIME_COL] >= 15) & (df[TIME_COL] <= 18)).to_numpy()
    test_mask = (df[TIME_COL] >= 19).to_numpy()
    clf_mid = LogisticRegression(max_iter=1000, random_state=seed)
    clf_mid.fit(X_mid_all[train_mask], y_all[train_mask])
    prob_mid_val = clf_mid.predict_proba(X_mid_all[val_mask])[:, 1]
    prob_mid_future = clf_mid.predict_proba(X_mid_all[test_mask])[:, 1]

    # 3) Flujo limpio de referencia: sin columna post-evento, split temporal estricto y Pipeline ajustado en train
    pipe = build_clean_pipeline(seed=seed)
    pipe.fit(splits.train[clean_cols], splits.train[TARGET_COL])
    prob_clean_val = pipe.predict_proba(splits.val[clean_cols])[:, 1]
    prob_clean_future = pipe.predict_proba(splits.test[clean_cols])[:, 1]

    m_broken_app = classification_summary(y_te_b, prob_broken_apparent)
    m_broken_fut = classification_summary(y_future, prob_broken_future)
    m_mid_val = classification_summary(splits.val[TARGET_COL].to_numpy(), prob_mid_val)
    m_mid_fut = classification_summary(y_future, prob_mid_future)
    m_clean_val = classification_summary(splits.val[TARGET_COL].to_numpy(), prob_clean_val)
    m_clean_fut = classification_summary(y_future, prob_clean_future)

    return {
        "train_rows": int(len(splits.train)),
        "val_rows": int(len(splits.val)),
        "test_rows": int(len(splits.test)),
        "train_positive_rate": round(float(splits.train[TARGET_COL].mean()), 4),
        "test_positive_rate": round(float(splits.test[TARGET_COL].mean()), 4),
        "broken_apparent": m_broken_app,
        "broken_deployed_future": m_broken_fut,
        "preprocessing_leak_val": m_mid_val,
        "preprocessing_leak_future": m_mid_fut,
        "clean_pipeline_val": m_clean_val,
        "clean_pipeline_future": m_clean_fut,
        "leakage_pr_auc_drop": round(m_broken_app["pr_auc"] - m_broken_fut["pr_auc"], 4),
        "clean_vs_broken_future_pr_auc_gain": round(m_clean_fut["pr_auc"] - m_broken_fut["pr_auc"], 4),
    }


def evaluate_cost_policy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fn: float = COST_FN_EUR,
    cost_fp: float = COST_FP_EUR,
) -> dict[str, Any]:
    """Evalúa matriz de confusión y coste económico esperado bajo un umbral fijo."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * cost_fn + fp * cost_fp)
    return {
        "threshold": round(float(threshold), 3),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "total_cost_eur": round(total_cost, 2),
        "cost_per_invoice_eur": round(total_cost / len(y_true), 2),
    }


def run_lab2_cost_threshold(
    df: pd.DataFrame,
    seed: int = 2026,
    cost_fn: float = COST_FN_EUR,
    cost_fp: float = COST_FP_EUR,
) -> dict[str, Any]:
    """Práctica 2: calibra umbral por coste en validación (M15-M18) y evalúa congelado en futuro (M19-M24)."""
    splits = make_temporal_splits(df)
    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pipe = build_clean_pipeline(seed=seed)
    pipe.fit(splits.train[clean_cols], splits.train[TARGET_COL])

    val_prob = pipe.predict_proba(splits.val[clean_cols])[:, 1]
    val_y = splits.val[TARGET_COL].to_numpy()
    test_prob = pipe.predict_proba(splits.test[clean_cols])[:, 1]
    test_y = splits.test[TARGET_COL].to_numpy()

    grid = np.round(np.linspace(0.05, 0.85, 81), 3)

    # Umbral por F1 en validación
    best_f1_t = 0.5
    best_f1 = -1.0
    for t in grid:
        score = f1_score(val_y, (val_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_f1_t = float(t)

    # Umbral por coste económico mínimo en validación
    best_cost_t = 0.5
    best_val_cost = float("inf")
    for t in grid:
        res_v = evaluate_cost_policy(val_y, val_prob, float(t), cost_fn=cost_fn, cost_fp=cost_fp)
        if res_v["total_cost_eur"] < best_val_cost:
            best_val_cost = res_v["total_cost_eur"]
            best_cost_t = float(t)

    # Regla de referencia Bayesiana teórica: t* = C_FP / (C_FP + C_FN)
    bayes_theoretical_t = round(float(cost_fp / (cost_fp + cost_fn)), 4)

    res_default = evaluate_cost_policy(test_y, test_prob, 0.50, cost_fn=cost_fn, cost_fp=cost_fp)
    res_f1 = evaluate_cost_policy(test_y, test_prob, best_f1_t, cost_fn=cost_fn, cost_fp=cost_fp)
    res_cost = evaluate_cost_policy(test_y, test_prob, best_cost_t, cost_fn=cost_fn, cost_fp=cost_fp)

    savings_vs_default = round(res_default["total_cost_eur"] - res_cost["total_cost_eur"], 2)
    savings_pct = round(100.0 * savings_vs_default / res_default["total_cost_eur"], 2)

    return {
        "cost_matrix": {"fn_eur": cost_fn, "fp_eur": cost_fp},
        "bayes_theoretical_threshold": bayes_theoretical_t,
        "default_050_future": res_default,
        "f1_tuned_val_future": res_f1,
        "cost_calibrated_val_future": res_cost,
        "savings_vs_default_eur": savings_vs_default,
        "savings_vs_default_pct": savings_pct,
    }


def _subgroup_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    thresholds: dict[str, float],
    cost_fn: float = COST_FN_EUR,
    cost_fp: float = COST_FP_EUR,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    tprs: list[float] = []
    fprs: list[float] = []
    total_cost = 0.0

    for g in sorted(np.unique(groups).tolist()):
        mask = groups == g
        yg = y_true[mask]
        pg = y_prob[mask]
        t = thresholds[g]
        ypred = (pg >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yg, ypred, labels=[0, 1]).ravel()
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = 1.0 - tpr
        cost_g = float(fn * cost_fn + fp * cost_fp)
        total_cost += cost_g
        tprs.append(tpr)
        fprs.append(fpr)
        out[g] = {
            "n": int(mask.sum()),
            "positive_rate": round(float(yg.mean()), 4),
            "threshold": round(float(t), 3),
            "tpr": round(tpr, 4),
            "fnr": round(fnr, 4),
            "fpr": round(fpr, 4),
            "selection_rate": round(float(ypred.mean()), 4),
            "cost_eur": round(cost_g, 2),
        }

    return {
        "groups": out,
        "equal_opportunity_tpr_gap": round(float(max(tprs) - min(tprs)), 4),
        "fpr_gap": round(float(max(fprs) - min(fprs)), 4),
        "total_cost_eur": round(total_cost, 2),
    }


def run_lab3_bias_audit(
    df: pd.DataFrame,
    seed: int = 2026,
    cost_fn: float = COST_FN_EUR,
    cost_fp: float = COST_FP_EUR,
) -> dict[str, Any]:
    """Práctica 3: audita disparidad de TPR/FPR por subgrupo y evalúa ajuste calibrado en validación."""
    splits = make_temporal_splits(df)
    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pipe = build_clean_pipeline(seed=seed)
    pipe.fit(splits.train[clean_cols], splits.train[TARGET_COL])

    val_prob = pipe.predict_proba(splits.val[clean_cols])[:, 1]
    val_y = splits.val[TARGET_COL].to_numpy()
    val_g = splits.val[GROUP_COL].to_numpy()

    test_prob = pipe.predict_proba(splits.test[clean_cols])[:, 1]
    test_y = splits.test[TARGET_COL].to_numpy()
    test_g = splits.test[GROUP_COL].to_numpy()

    # Umbral único óptimo por coste de Lab 2
    lab2 = run_lab2_cost_threshold(df, seed=seed, cost_fn=cost_fn, cost_fp=cost_fp)
    global_t = float(lab2["cost_calibrated_val_future"]["threshold"])
    unique_groups = sorted(np.unique(test_g).tolist())
    global_thresholds = {g: global_t for g in unique_groups}
    pre_audit = _subgroup_metrics(test_y, test_prob, test_g, global_thresholds, cost_fn=cost_fn, cost_fp=cost_fp)

    # Mitigación educativa en validación: ajustar umbral por subgrupo buscando TPR objetivo de A en validación
    grid = np.round(np.linspace(0.03, 0.50, 95), 3)
    ref_group = unique_groups[0]
    ref_mask_v = val_g == ref_group
    ref_tpr_val = float(recall_score(val_y[ref_mask_v], (val_prob[ref_mask_v] >= global_t).astype(int), zero_division=0))

    eq_opp_thresholds: dict[str, float] = {ref_group: global_t}
    for g in unique_groups[1:]:
        mg = val_g == g
        best_t = global_t
        best_diff = float("inf")
        for t in grid:
            tpr_g = float(recall_score(val_y[mg], (val_prob[mg] >= t).astype(int), zero_division=0))
            diff = abs(tpr_g - ref_tpr_val)
            if diff < best_diff:
                best_diff = diff
                best_t = float(t)
        eq_opp_thresholds[g] = best_t

    post_audit = _subgroup_metrics(test_y, test_prob, test_g, eq_opp_thresholds, cost_fn=cost_fn, cost_fp=cost_fp)

    return {
        "group_column": GROUP_COL,
        "global_threshold_audit_future": pre_audit,
        "equal_opportunity_mitigated_future": post_audit,
        "tpr_gap_delta": round(
            post_audit["equal_opportunity_tpr_gap"] - pre_audit["equal_opportunity_tpr_gap"],
            4,
        ),
        "cost_delta_eur": round(
            post_audit["total_cost_eur"] - pre_audit["total_cost_eur"],
            2,
        ),
    }


def run_all_benchmarks(seed: int = 2026) -> dict[str, Any]:
    """Ejecuta las 3 prácticas reproducibles sobre el dataset sintético y devuelve todas las métricas."""
    df = generate_synthetic_sme_dataset(seed=seed)
    return {
        "metadata": {
            "dataset_type": "100% sintético (facturas B2B PYME simuladas)",
            "seed": seed,
            "n_rows": int(len(df)),
            "months_range": [int(df[TIME_COL].min()), int(df[TIME_COL].max())],
            "overall_positive_rate": round(float(df[TARGET_COL].mean()), 4),
        },
        "lab1_leakage": run_lab1_leakage(df, seed=seed),
        "lab2_cost_threshold": run_lab2_cost_threshold(df, seed=seed),
        "lab3_bias_audit": run_lab3_bias_audit(df, seed=seed),
    }
