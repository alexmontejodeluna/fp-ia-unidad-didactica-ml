# Guía de Corrección Docente · Módulo 5072 (UD ML)

## 1. Flujo de evaluación en aula

1. Comprobar ejecución automática de cada entrega:
   ```bash
   fp-ud-ml check --target soluciones
   ```
   *(En corrección de entregas de alumnos, apuntar `--target` a la carpeta de cada estudiante o copiar sus tres scripts a una carpeta aislada).*
2. Revisar la coherencia entre código y explicación en la defensa oral breve (3 min por alumno/pareja).

## 2. Errores frecuentes del alumnado y cómo detectarlos

- **Error A («Mi modelo saca 0,98 de ROC-AUC en test»):** dejó `dias_gestion_cobro` o usó `train_test_split` aleatorio. *Pregunta de defensa:* «Si emites la factura hoy, ¿de dónde sale el valor de `dias_gestion_cobro`?»
- **Error B («He quitado la columna pero mi métrica bajó algo al usar Pipeline»):** al quitar la fuga de preprocesado (`StandardScaler` sobre todo el CSV), la estimación deja de estar inflada artificialmente. *Pregunta:* «¿Por qué un modelo con menor AUC en validación puede ser más honesto para producción?»
- **Error C («He buscado el mejor umbral mirando la tabla de test»):** sobreajuste del umbral al holdout `M19-M24`. *Pregunta:* «¿Por qué el umbral debe congelarse tras `M15-M18` antes de tocar `M19-M24`?»
- **Error D («Igualar el TPR entre zonas siempre mejora todo»):** no siempre; si las distribuciones de riesgo o faltantes difieren, igualar el `TPR` suele elevar las revisiones manuales (`FPR`) o modificar el coste total en un segmento. Hay que mostrar ambos números, no ocultar el compromiso.
