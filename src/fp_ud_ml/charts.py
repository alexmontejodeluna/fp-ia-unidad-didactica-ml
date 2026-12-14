"""Generador del panel visual de resultados para la UD del Módulo 5072."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_overview_chart(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Genera una figura limpia de 3 paneles sobre fondo blanco legible en móvil."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=200, facecolor="#ffffff")
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.06, right=0.97, wspace=0.30)

    fig.suptitle(
        "FP IA y Big Data (Módulo 5072): por qué fallan los modelos en producción",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "2.400 facturas B2B sintéticas (M1-M14 train, M15-M18 val, M19-M24 futuro) · Matriz de costes: FN = 900 € vs FP = 120 €",
        ha="center",
        fontsize=10.2,
        color="#475569",
    )

    # --- Panel A: Fuga de datos (PR-AUC aparente vs futuro real) ---
    ax = axes[0]
    ax.set_facecolor("#ffffff")
    l1 = metrics["lab1_leakage"]
    labels_a = ["Con fuga\n(aparente)", "Con fuga\n(futuro real)", "Pipeline limpio\n(futuro real)"]
    vals_a = [
        l1["broken_apparent"]["pr_auc"],
        l1["broken_deployed_future"]["pr_auc"],
        l1["clean_pipeline_future"]["pr_auc"],
    ]
    colors_a = ["#94a3b8", "#dc2626", "#0284c7"]
    bars_a = ax.bar(labels_a, vals_a, color=colors_a, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("PR-AUC (Precision-Recall AUC)", fontsize=9.8, color="#1e293b")
    ax.set_title("A. Efecto de la fuga de datos", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8.8)
    for bar, v in zip(bars_a, vals_a):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.025,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    # --- Panel B: Coste económico en futuro M19-M24 ---
    ax = axes[1]
    ax.set_facecolor("#ffffff")
    l2 = metrics["lab2_cost_threshold"]
    labels_b = [
        f"Umbral defecto\n(t = {l2['default_050_future']['threshold']:.2f})",
        f"Umbral F1 val\n(t = {l2['f1_tuned_val_future']['threshold']:.2f})",
        f"Umbral coste val\n(t = {l2['cost_calibrated_val_future']['threshold']:.2f})",
    ]
    vals_b = [
        l2["default_050_future"]["total_cost_eur"] / 1000.0,
        l2["f1_tuned_val_future"]["total_cost_eur"] / 1000.0,
        l2["cost_calibrated_val_future"]["total_cost_eur"] / 1000.0,
    ]
    colors_b = ["#dc2626", "#f59e0b", "#059669"]
    bars_b = ax.bar(labels_b, vals_b, color=colors_b, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax.set_ylim(0, max(vals_b) * 1.22)
    ax.set_ylabel("Coste total en holdout M19-M24 (k€)", fontsize=9.8, color="#1e293b")
    ax.set_title("B. Calibración por costes (FN/FP)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8.6)
    for bar, v in zip(bars_b, vals_b):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(vals_b) * 0.025,
            f"{v:.1f} k€",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    # --- Panel C: Auditoría de equidad por subgrupo ---
    ax = axes[2]
    ax.set_facecolor("#ffffff")
    l3 = metrics["lab3_bias_audit"]
    pre_g = l3["global_threshold_audit_future"]["groups"]
    post_g = l3["equal_opportunity_mitigated_future"]["groups"]
    g_names = ["Zona A\n(Metropolitana)", "Zona B\n(Rural/Ind.)"]
    pre_tpr = [pre_g["A_metropolitana"]["tpr"] * 100.0, pre_g["B_rural_industrial"]["tpr"] * 100.0]
    post_tpr = [post_g["A_metropolitana"]["tpr"] * 100.0, post_g["B_rural_industrial"]["tpr"] * 100.0]

    x = np.arange(len(g_names))
    w = 0.34
    b1 = ax.bar(x - w / 2, pre_tpr, width=w, color="#64748b", label="Umbral global", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(x + w / 2, post_tpr, width=w, color="#0284c7", label="Ajuste Equal Opp.", edgecolor="#1e293b", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(g_names, fontsize=9.0)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Detección de impagos TPR (%)", fontsize=9.8, color="#1e293b")
    ax.set_title("C. Auditoría de subgrupos (M19-M24)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 2.0,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#0f172a",
            )

    fig.text(
        0.5,
        0.025,
        "Datos 100 % sintéticos (semilla=2026) · Alineado con RD 279/2021 y RD 497/2024 (RA3, RA6) · Alejandro Montejo de Luna",
        ha="center",
        fontsize=8.8,
        color="#64748b",
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    return out
