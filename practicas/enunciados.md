# Enunciados de Prácticas · UD Módulo 5072

Todos los ejercicios trabajan sobre el archivo **100 % sintético** `data/pyme_riesgo_sintetico.csv` (2.400 facturas B2B simuladas en 24 meses, `mes` 1 a 24).

## Cómo ejecutar y comprobar tu progreso

```bash
fp-ud-ml check --target practicas
```

Al inicio, las 3 comprobaciones deben dar **FAIL** porque las plantillas contienen errores intencionados o apartados `TODO`.

---

## Práctica 1 · Detección y corrección de fuga de datos (`practicas/p1_fuga_datos.py`)

La empresa simulada emite la predicción **en el momento de emitir la factura**. En los datos históricos aparece la columna `dias_gestion_cobro`, que registra cuántos días duró la gestión de cobro *después* del vencimiento.

1. **Ruta guiada:** localiza las tres fuentes de fuga en `resolver_practica_1`:
   - inclusión de `LEAKY_POST_EVENT_FEATURE`;
   - uso de `train_test_split` aleatorio mezclando meses pasados y futuros;
   - ajuste de `StandardScaler` y `SimpleImputer` sobre todo el DataFrame antes de dividir.
2. **Práctica base:** corrige los tres fallos usando `make_temporal_splits(df)` (`M1-M14` train, `M15-M18` val, `M19-M24` test) y `build_clean_pipeline(seed=seed)` ajustado únicamente sobre `train_df`.
3. **Reto de ampliación:** compara el `PR-AUC` y el `Brier Score` entre el modelo roto desplegado en `M19-M24` (cuando `dias_gestion_cobro = 0`) y tu `Pipeline` limpio.

---

## Práctica 2 · Umbral de decisión y matriz de costes (`practicas/p2_umbral_costes.py`)

Un impago no detectado (`FN`) cuesta **900 €**; una revisión manual innecesaria (`FP`) cuesta **120 €**.

1. **Ruta guiada:** usa `evaluate_cost_policy(val_y, val_prob, t, cost_fn=cost_fn, cost_fp=cost_fp)` dentro de un bucle sobre `np.linspace(0.05, 0.85, 81)`.
2. **Práctica base:** encuentra el umbral `t*` que minimiza el coste en validación (`M15-M18`) sin consultar `test_y` y evalúa ese umbral congelado en `M19-M24` frente al umbral por defecto `0.50`.
3. **Reto de ampliación:** compara tu umbral empírico con el umbral teórico de Bayes `C_FP / (C_FP + C_FN)` y explica por qué pueden diferir si las probabilidades no están perfectamente calibradas.

---

## Práctica 3 · Auditoría de disparidad por subgrupos (`practicas/p3_auditoria_sesgos.py`)

El campo `zona_geografica` distingue entre `A_metropolitana` y `B_rural_industrial`.

1. **Ruta guiada:** calcula `TPR`, `FNR` y `FPR` por separado para cada zona en el holdout futuro `M19-M24` con el umbral global de la Práctica 2.
2. **Práctica base:** implementa una calibración de umbral por grupo en validación (`M15-M18`) orientada a reducir la brecha `|TPR_A - TPR_B|` (Equal Opportunity) y verifica el resultado en `M19-M24`.
3. **Reto de ampliación:** documenta el impacto en coste total (€) y en falsas alarmas (`FPR`) al igualar el `TPR`, y vincula el análisis con el principio de supervisión humana del Anexo III del EU AI Act.
