# Programación Didáctica · Unidad de Trabajo (12 horas)

## Evaluación rigurosa, fuga de datos, matriz de costes y sesgos en Aprendizaje Automático

> **Material docente completo y listo para aula** · Curso de Especialización en **Inteligencia Artificial y Big Data** (Formación Profesional de Grado Superior, 600 h, 36 ECTS).  
> **Autor:** Alejandro Montejo de Luna · **Licencia:** MIT · **Datos:** 100 % sintéticos reproducibles (`seed=2026`).

---

## 1. Marco normativo vigente (verificado en BOE)

1. **Real Decreto 279/2021, de 20 de abril** (`BOE-A-2021-7686`, BOE n.º 111 de 10/05/2021): establece el Curso de Especialización en Inteligencia Artificial y Big Data (FP de Grado Superior, familia profesional *Informática y Comunicaciones*) y fija los aspectos básicos de su currículo (Anexo I: Resultados de Aprendizaje, Criterios de Evaluación y contenidos básicos).
2. **Real Decreto 497/2024, de 21 de mayo** (`BOE-A-2024-10682`, BOE n.º 129 de 28/05/2024): modifica los artículos 2, 9, 11 y el Anexo III (especialidades del profesorado tras el RD 800/2022) y suprime el artículo 12 y la disposición adicional cuarta, adaptando el título a la **Ley Orgánica 3/2022** y al **Real Decreto 659/2023** (Grado E). **No modifica los Resultados de Aprendizaje ni los Criterios de Evaluación del Anexo I.**
3. **Concreción horaria:**
   - **Módulo principal:** `5072. Sistemas de Aprendizaje Automático` — **5 ECTS** · **50 horas** mínimas básicas estatales (RD 279/2021) / **90 horas** en la implantación autonómica completa de 600 h (p. ej., oferta andaluza: `5071`=90 h, `5072`=90 h, `5073`=210 h, `5074`=90 h, `5075`=120 h).
   - **Duración de esta Unidad Didáctica:** **12 horas** (6 sesiones de 2 horas), ubicadas tras la introducción al aprendizaje supervisado (`5072.RA1`–`RA2`).
4. **Marco ético-legal transversal:** Reglamento (UE) 2024/1689 (**EU AI Act**): artículo 4 (alfabetización en IA) y Anexo III (gestión de riesgos, calidad de datos y supervisión humana en sistemas de alto riesgo, incluida evaluación de solvencia y educación).

---

## 2. Trazabilidad curricular oficial (BOE-A-2021-7686)

| Código BOE | Resultado de Aprendizaje (literal BOE) | Criterios de Evaluación trabajados (literal BOE) | Práctica / Evidencia | Peso en UD |
|---|---|---|---|---|
| `5072.RA3` | *Aplica algoritmos de aprendizaje supervisado, optimizando el resultado del modelo y minimizando los riesgos asociados.* | **b)** Selección train/val/test · **c)** Construcción con características relevantes · **d)** Evaluación en validación · **e)** Ajuste de parámetros · **g)** Detección y minimización de riesgos · **h)** Validación final en prueba | Práctica 1 (`p1_fuga_datos.py`) + Práctica 2 (`p2_umbral_costes.py`) + contrato automático | **60 %** |
| `5072.RA6` | *Valora la calidad de los resultados obtenidos en la práctica con sistemas de aprendizaje automático integrando principios fundamentales de la computación.* | **a)** Conveniencia de los algoritmos propuestos · **b)** Evaluación práctica de principios y técnicas | Informe comparativo, defensa técnica breve y reproducibilidad | **20 %** |
| `5071.RA6` *(transversal)* | *Aplica principios legales y éticos al desarrollo de la Inteligencia Artificial integrándolos como parte del proceso.* | **b)** Privacidad · **d)** *Security by design* · **e)** *Privacy by design* · **f)** Identificación y corrección de sesgos | Práctica 3 (`p3_auditoria_sesgos.py`) + ficha de riesgos | **20 %** |

---

## 3. Escaleta sesión a sesión (6 sesiones × 2 h = 12 h)

Todas las sesiones siguen el ciclo activo **Conecta → Muestra → Haz → Revisa → Cierra**, garantizando **al menos el 58 % del tiempo (7 h / 12 h) de práctica real del alumnado** en ordenador.

| Sesión | Título y foco | Distribución temporal (120 min) | Producto / Evidencia |
|---|---|---|---|
| **S1 (2 h)** | **La ilusión de la métrica perfecta: fuga temporal y variables post-evento** | 10' Conecta · 25' Muestra (diagnóstico de `p1_fuga_datos.py` roto) · 55' Haz (P1) · 20' Revisa · 10' Cierra | Identificación de `dias_gestion_cobro` y partición `M1-M14 / M15-M18 / M19-M24` |
| **S2 (2 h)** | **Preprocesado sin fuga: `ColumnTransformer` y `Pipeline` en `scikit-learn`** | 10' Conecta · 20' Muestra · 60' Haz (completar P1 + pruebas automáticas) · 20' Revisa · 10' Cierra | `p1_fuga_datos.py` superando `fp-ud-ml check` |
| **S3 (2 h)** | **Por qué el `accuracy` y el umbral `0,50` cuestan dinero en PYMEs** | 10' Conecta · 25' Muestra (PR-AUC, Brier y matriz FN/FP) · 55' Haz (P2) · 20' Revisa · 10' Cierra | Curva de coste esperado en validación `M15-M18` |
| **S4 (2 h)** | **Calibración del umbral óptimo congelado y prueba en futuro real** | 10' Conecta · 15' Muestra · 65' Haz (cerrar P2 + análisis de sensibilidad FN/FP) · 20' Revisa · 10' Cierra | `p2_umbral_costes.py` en verde + tabla de ahorro en `M19-M24` |
| **S5 (2 h)** | **Auditoría de sesgos por subgrupo y mitigación en validación** | 10' Conecta · 25' Muestra (TPR, FNR, FPR, Equal Opportunity, EU AI Act) · 55' Haz (P3) · 20' Revisa · 10' Cierra | `p3_auditoria_sesgos.py` + análisis del compromiso equidad/coste |
| **S6 (2 h)** | **Evaluación integradora, verificación automática y defensa oral (3 min)** | 15' Ejecución final `fp-ud-ml check` · 75' Defensas técnicas breves por parejas · 20' Retroalimentación con rúbrica · 10' Cierre | Entrega final evaluada sobre los 5 criterios (0–10) |

---

## 4. Atención a la diversidad (3 niveles) y Plan B sin hardware pesado

- **Nivel 1 · Ruta guiada (refuerzo):** plantilla con esqueleto completo, comentarios guía línea a línea y tabla de verificación paso a paso (`practicas/enunciados.md`).
- **Nivel 2 · Práctica base (estándar del grupo):** el alumno diagnostica los 3 errores de fuga de datos, construye el `Pipeline`, optimiza el umbral en validación y audita los dos subgrupos geográficos.
- **Nivel 3 · Reto de ampliación (altas capacidades):** añadir calibración isotónica/Platt (`CalibratedClassifierCV`), curva de sensibilidad del coste (`FN/FP` de 5:1 a 30:1) y auditoría cruzada por `tipo_pyme` (`micro`, `pequena`, `mediana`).
- **Plan B de infraestructura (cero GPU / sin red en examen):** todo el proyecto funciona en CPU estándar con Python >= 3.11 y `scikit-learn` sobre un CSV local de 2.400 filas (< 250 KB), ejecutándose en menos de 2 segundos.

---

## 5. Integridad evaluativa frente al uso de asistentes de IA

Los asistentes generativos pueden usarse en clase **exclusivamente como apoyo de depuración** bajo tres controles docentes:
1. El código final debe superar `fp-ud-ml check`, que comprueba estructuralmente la ausencia de columnas post-evento y la separación temporal estricta.
2. Ninguna calificación se otorga por captura de métricas en *notebook*: las métricas deben salir del `Pipeline` congelado evaluado en `M19-M24`.
3. En la sesión S6 cada estudiante responde **3 minutos de defensa oral** sobre *por qué* colapsó la métrica aparente, *por qué* no puede ajustarse el umbral sobre `test` y qué coste operativo supone equilibrar el `TPR` entre zonas.
