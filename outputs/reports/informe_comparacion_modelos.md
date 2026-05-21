# Comparación de modelos: Regresión logística vs Random Forest

**Variable objetivo:** `Mora` | **Excluida:** `atraso`

## Resumen
- **Mejor AUC-ROC en prueba:** Random Forest
- AUC Regresión logística: **0.6229**
- AUC Random Forest: **0.6305**

Misma partición 80/20 estratificada y mismos predictores.

## Tabla de métricas (prueba)

| Métrica | Regresión logística | Random Forest | Mejor |
|---------|---------------------|---------------|-------|
| AUC-ROC | 0.6229 | 0.6305 | Random Forest |
| Gini | 0.2458 | 0.2609 | Random Forest |
| KS | 0.1956 | 0.2124 | Random Forest |
| Accuracy | 0.5925 | 0.7421 | Random Forest |
| Precision | 0.2251 | 0.2968 | Random Forest |
| Recall | 0.5883 | 0.3963 | Regresión logística |
| F1 | 0.3256 | 0.3394 | Random Forest |

## Archivos
- Logística: `C:\Users\USER\Desktop\ARCHIVOS_BOOTCAMP\Proyecto_Final\outputs\models\logistic_regression_mora.joblib`
- Random Forest: `C:\Users\USER\Desktop\ARCHIVOS_BOOTCAMP\Proyecto_Final\outputs\models\random_forest_mora.joblib`
- Gráficos: `17_comparacion_roc_modelos.png`, `18_comparacion_metricas_modelos.png`
- ROC individual: `11_*` (logística), `15_*` (RF)
- Importancia RF: `16_importancia_random_forest.png`