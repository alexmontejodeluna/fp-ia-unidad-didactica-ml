# Unidad Didáctica FP · IA y Big Data (Módulo 5072): Fuga de Datos, Costes y Sesgos

[![Tests](https://github.com/alexmontejodeluna/fp-ia-unidad-didactica-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/fp-ia-unidad-didactica-ml/actions/workflows/tests.yml)
[![Licencia: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Material docente listo para el aula** (12 horas, 6 sesiones × 2 h) alineado con el **Curso de Especialización en Inteligencia Artificial y Big Data** (FP de Grado Superior). Combina programación didáctica oficial, prácticas en Python con plantillas iniciales (*starter*) y soluciones de referencia, rúbrica analítica JSON/Markdown, verificador automático de contratos de código y un *benchmark* reproducible con datos 100 % sintéticos.

![Resultados reproducibles de la Unidad Didáctica del Módulo 5072](assets/ud_ml_leakage_overview.png)

---

## Encaje normativo vigente (verificado en BOE)

- **Real Decreto 279/2021, de 20 de abril** ([`BOE-A-2021-7686`](https://www.boe.es/buscar/act.php?id=BOE-A-2021-7686)): establece el Curso de especialización en Inteligencia Artificial y Big Data (600 h, 36 ECTS, Familia Informática y Comunicaciones).
- **Real Decreto 497/2024, de 21 de mayo** ([`BOE-A-2024-10682`](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-10682)): actualiza aspectos organizativos, acceso y especialidades del profesorado (arts. 2, 9, 11 y Anexo III) en adaptación a la **LO 3/2022** y al **RD 659/2023**, manteniendo íntegros los Resultados de Aprendizaje y Criterios de Evaluación del Anexo I.
- **Módulos y RA/CE cubiertos:**
  - **5072 · Sistemas de Aprendizaje Automático** (5 ECTS; 50 h mínimas estatales / 90 h en currículo autonómico completo): `RA3` (`b, c, d, e, g, h`) y `RA6` (`a, b`).
  - **5071 · Modelos de Inteligencia Artificial** (transversal): `RA6` (`b, d, e, f` — privacidad, *security/privacy by design* y sesgos).
- **Marco europeo:** Reglamento (UE) 2024/1689 (**EU AI Act**), art. 4 (alfabetización en IA) y Anexo III (riesgos y supervisión humana).

---

## Resultados reproducibles de referencia (`seed=2026`, 2.400 registros sintéticos)

Todos los datos (`data/pyme_riesgo_sintetico.csv`) son **100 % sintéticos** (facturas B2B de PYMEs simuladas en 24 meses con deriva temporal, tasa global de impago `12,71 %` y columna trampa post-evento `dias_gestion_cobro`). Ninguna cifra procede de alumnos ni empresas reales. Todas las cifras proceden de [`results/metrics.json`](results/metrics.json).

### Práctica 1 · Impacto de la fuga de datos (`M1-M14` train, `M15-M18` val, `M19-M24` test futuro)

| Flujo evaluado | PR-AUC | ROC-AUC | Brier | Recall (t=0,50) | Lectura docente |
|---|---|---|---|---|---|
| Flujo roto aparente (split aleatorio + scaling global + `dias_gestion_cobro`) | `1,0000` | `1,0000` | `0,0003` | `100,0 %` | Ilusión total de laboratorio |
| Flujo roto desplegado en futuro `M19-M24` (sin dato post-evento al facturar) | `0,4529` | `0,7463` | `0,1594` | `0,0 %` | Colapso en producción (`−0,5471` PR-AUC) |
| **Pipeline limpio temporal** (sin variable post-evento, `Pipeline` solo en train) | **`0,5080`** | **`0,7716`** | **`0,1074`** | **`20,8 %`** | Estimación honesta y calibrada |

### Práctica 2 · Calibración de umbral por matriz de costes (`FN = 900 €`, `FP = 120 €`) en `M19-M24`

| Política de decisión (umbral congelado tras `M15-M18`) | Umbral `t` | Recall | Precisión | Coste total `M19-M24` | Coste / factura |
|---|---|---|---|---|---|
| Umbral por defecto | `0,50` | `20,8 %` | `74,1 %` | `69.240 €` | `115,40 €` |
| Umbral máximo F1 en validación | `0,18` | `56,3 %` | `36,0 %` | `49.320 €` | `82,20 €` |
| **Umbral calibrado por coste en validación** *(teórico Bayes `0,1176`)* | **`0,11`** | **`72,9 %`** | **`27,7 %`** | **`45.360 €`** | **`75,60 €` (−34,49 %, 23.880 € ahorrados)** |

### Práctica 3 · Auditoría de subgrupos (`zona_geografica`) en `M19-M24`

- Con el umbral global (`t = 0,11`): `A_metropolitana` (`n=389`, tasa impago `16,71 %`) obtiene `TPR = 70,77 %` y `FPR = 33,95 %`; `B_rural_industrial` (`n=211`, tasa `14,69 %`, `28 %` de nulos en utilización de crédito) obtiene `TPR = 77,42 %` y `FPR = 40,56 %` (brecha de `TPR = 6,65 pp`, brecha de `FPR = 6,60 pp`).
- Al recalibrar umbrales por grupo en validación `M15-M18` (`t_A = 0,110`, `t_B = 0,115`), en el futuro `M19-M24` la brecha de `FPR` baja de `6,60 pp` a `3,83 pp` y el coste total desciende en `600 €` (`44.760 €`), aunque la brecha de `TPR` permanece en `6,65 pp` por el tamaño discreto de positivos en `B_rural_industrial` (`n=31` impagos en test).

---

## Estructura del repositorio

```text
├── docs/
│   ├── programacion_ud.md       # Programación didáctica (12 h, 6 sesiones, 3 niveles, Plan B CPU)
│   └── rubrica_evaluacion.md    # Rúbrica analítica de 5 criterios (0-10) ligada a RA/CE del BOE
├── rubrics/
│   └── rubrica_ud_5072.json     # Rúbrica estructurada legible por máquina
├── practicas/
│   ├── enunciados.md            # Guía alumno (Ruta guiada / Base / Ampliación)
│   └── p1_fuga_datos.py, p2_umbral_costes.py, p3_auditoria_sesgos.py
├── soluciones/
│   ├── guia_correccion_docente.md
│   └── p1_fuga_datos.py, p2_umbral_costes.py, p3_auditoria_sesgos.py
├── src/fp_ud_ml/                # Generador sintético, benchmarks, evaluador de contratos y gráficos
├── results/metrics.json         # Métricas reproducibles verificadas por CI
└── tests/                       # Pruebas de determinismo, soluciones (PASS), plantillas (FAIL) y rúbrica
```

---

## Reproducción rápida (100 % CPU, < 5 s)

```bash
python -m venv .venv
# En Linux/macOS: source .venv/bin/activate | En Windows: .venv\Scripts\activate
pip install -e ".[dev]"

fp-ud-ml run-benchmark
fp-ud-ml check --target soluciones   # Debe devolver código 0 (3/3 contratos superados)
fp-ud-ml check --target practicas    # Debe devolver código 1 (0/3 antes de resolver)
pytest -q
```

> **Integración continua (CI):** la definición de GitHub Actions está incluida en [`ci/tests.yml`](ci/tests.yml) (lista para moverse a `.github/workflows/tests.yml`). Localmente, `pytest -q` (`8 passed`) y `fp-ud-ml check --target soluciones` (`3/3`) han sido verificados en verde.

---

## Limitaciones explícitas

1. **Datos sintéticos:** los 2.400 registros siguen ecuaciones paramétricas conocidas; su función es didáctica y diagnóstica, no representan la morosidad real de ningún sector ni entidad concreta.
2. **Modelo lineal intencionado:** se emplea regresión logística para aislar el impacto de la fuga de datos, los umbrales de coste y la disparidad por subgrupos sin ocultar el comportamiento bajo cajas negras.
3. **Tamaño muestral por subgrupo en test:** `B_rural_industrial` contiene `211` facturas (`31` impagos) en `M19-M24`, por lo que variaciones pequeñas en el umbral validado pueden no mover el conteo discreto de verdaderos positivos.

---

**Autor:** Alejandro Montejo de Luna · **Licencia:** [MIT](LICENSE)
