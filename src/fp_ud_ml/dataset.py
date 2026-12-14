"""Generador determinista de datos 100 % sintéticos de riesgo de impago B2B para prácticas de FP."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "antiguedad_meses",
    "importe_factura_eur",
    "facturas_abiertas",
    "retraso_historico_dias",
    "ratio_utilizacion_credito",
    "margen_sector_pct",
    "incidencias_soporte_90d",
]

CATEGORICAL_FEATURES = ["tipo_pyme", "zona_geografica"]

LEAKY_POST_EVENT_FEATURE = "dias_gestion_cobro"
TARGET_COL = "impago"
TIME_COL = "mes"
GROUP_COL = "zona_geografica"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_synthetic_sme_dataset(
    n_rows: int = 2400,
    seed: int = 2026,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Genera un dataset sintético de facturas B2B de PYMEs españolas (24 meses).

    Todos los registros son 100 % sintéticos y reproducibles con semilla fija.
    Incluye deriva temporal realista, valores faltantes, disparidad por segmento
    y una columna trampa post-evento (`dias_gestion_cobro`) que provoca fuga de datos.
    """
    rng = np.random.default_rng(seed)

    mes = np.repeat(np.arange(1, 25), n_rows // 24)
    if len(mes) < n_rows:
        mes = np.concatenate([mes, rng.integers(1, 25, size=n_rows - len(mes))])
    mes = mes[:n_rows]

    zona_geografica = rng.choice(
        ["A_metropolitana", "B_rural_industrial"],
        size=n_rows,
        p=[0.65, 0.35],
    )
    tipo_pyme = rng.choice(
        ["micro", "pequena", "mediana"],
        size=n_rows,
        p=[0.45, 0.38, 0.17],
    )

    # Deriva macroeconómica gradual en los 24 meses (empeoramiento leve de retrasos y uso de crédito)
    drift = (mes - 1) / 23.0

    antiguedad_meses = np.clip(
        rng.gamma(shape=3.2, scale=14.0, size=n_rows)
        - np.where(zona_geografica == "B_rural_industrial", 6.0, 0.0),
        3.0,
        180.0,
    ).round(1)

    importe_factura_eur = np.clip(
        rng.lognormal(mean=7.45, sigma=0.58, size=n_rows),
        250.0,
        24000.0,
    ).round(2)

    facturas_abiertas = rng.poisson(lam=2.1 + 0.6 * drift, size=n_rows)

    retraso_historico_dias = np.clip(
        rng.gamma(shape=1.8, scale=4.2, size=n_rows) + 3.2 * drift,
        0.0,
        60.0,
    ).round(1)

    ratio_utilizacion_credito = np.clip(
        rng.beta(a=2.3, b=3.1, size=n_rows) + 0.08 * drift,
        0.02,
        0.99,
    ).round(3)

    margen_sector_pct = np.clip(
        rng.normal(loc=11.5, scale=4.2, size=n_rows),
        1.5,
        28.0,
    ).round(2)

    incidencias_soporte_90d = rng.poisson(
        lam=0.75 + 0.35 * (zona_geografica == "B_rural_industrial"),
        size=n_rows,
    )

    # Modelo latente de riesgo real (solo usa información disponible al emitir la factura)
    size_effect = np.where(tipo_pyme == "micro", 0.35, np.where(tipo_pyme == "pequena", 0.10, -0.25))
    zona_effect = np.where(zona_geografica == "B_rural_industrial", -0.35, 0.0)

    logit = (
        -4.15
        + 0.125 * retraso_historico_dias
        + 2.35 * ratio_utilizacion_credito
        + 0.22 * facturas_abiertas
        + 0.34 * incidencias_soporte_90d
        - 0.018 * antiguedad_meses
        - 0.075 * margen_sector_pct
        + 0.24 * np.log1p(importe_factura_eur / 1500.0)
        + 0.30 * drift
        + size_effect
        + zona_effect
        + rng.normal(0.0, 0.30, size=n_rows)
    )
    prob_impago = _sigmoid(logit)
    impago = rng.binomial(n=1, p=prob_impago, size=n_rows).astype(int)

    # Valores faltantes realistas (mayor tasa en zona B por menor digitalización documental)
    miss_prob_util = np.where(zona_geografica == "B_rural_industrial", 0.28, 0.04)
    miss_mask_util = rng.random(n_rows) < miss_prob_util
    ratio_util_out = ratio_utilizacion_credito.astype(float)
    ratio_util_out[miss_mask_util] = np.nan

    miss_mask_margen = rng.random(n_rows) < 0.05
    margen_out = margen_sector_pct.astype(float)
    margen_out[miss_mask_margen] = np.nan

    # Variable trampa POST-EVENTO: los días de gestión de cobro ocurren DESPUÉS del vencimiento/impago.
    # Si el alumno no la excluye, el modelo aprende una correlación espuria que no existe al emitir la factura.
    dias_gestion_cobro = np.where(
        impago == 1,
        np.clip(rng.normal(loc=18.5, scale=4.5, size=n_rows), 4.0, 40.0),
        np.clip(rng.exponential(scale=1.1, size=n_rows), 0.0, 6.0),
    ).round(1)

    df = pd.DataFrame(
        {
            "id_factura": [f"SYN-{i + 1:05d}" for i in range(n_rows)],
            "mes": mes,
            "antiguedad_meses": antiguedad_meses,
            "importe_factura_eur": importe_factura_eur,
            "facturas_abiertas": facturas_abiertas,
            "retraso_historico_dias": retraso_historico_dias,
            "ratio_utilizacion_credito": ratio_util_out,
            "margen_sector_pct": margen_out,
            "incidencias_soporte_90d": incidencias_soporte_90d,
            "tipo_pyme": tipo_pyme,
            "zona_geografica": zona_geografica,
            "dias_gestion_cobro": dias_gestion_cobro,
            "impago": impago,
        }
    )

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df
