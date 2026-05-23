# Modelo: Random Forest — Probabilidad de impago

## Objetivo
Predecir **P(Mora=1)** — probabilidad de que el cliente esté en mora.

## Diseño del modelo
- Variable dependiente: **Mora** (0 = al día, 1 = en mora).
- **`atraso`:** eliminada en la limpieza; no participa en EDA ni en el modelo.
- Predictores: 17 variables (numéricas estandarizadas + categóricas codificadas one-hot).
- Algoritmo: **Random Forest**.
- Partición: 78392 entrenamiento / 19598 prueba (estratificada, 80/20).

## Métricas (conjunto de prueba)

| Métrica | Valor |
|---------|-------|
| AUC-ROC | 0.7391 |
| Gini | 0.4782 |
| KS | 0.3492 |
| Accuracy | 0.6745 |
| Precision (Mora) | 0.5593 |
| Recall (Mora) | 0.6716 |
| F1 (Mora) | 0.6103 |
| AUC-ROC entrenamiento | 0.7994 |

## Matriz de confusión (prueba)

```
                 Pred 0    Pred 1
Real 0 (no mora)    8222      3937
Real 1 (mora)       2443      4996
```


## Importancia de variables
```json
[
  {
    "variable": "utilizacion_credito",
    "importancia": 0.2765
  },
  {
    "variable": "score",
    "importancia": 0.1178
  },
  {
    "variable": "exp_sf",
    "importancia": 0.1089
  },
  {
    "variable": "deuda_sf",
    "importancia": 0.0732
  },
  {
    "variable": "linea_sf",
    "importancia": 0.0526
  },
  {
    "variable": "clasif_sbs_D",
    "importancia": 0.0513
  },
  {
    "variable": "dias_lab",
    "importancia": 0.0494
  },
  {
    "variable": "clasif_sbs_B",
    "importancia": 0.0441
  },
  {
    "variable": "edad",
    "importancia": 0.0356
  },
  {
    "variable": "ingreso",
    "importancia": 0.0306
  },
  {
    "variable": "uso_productos_financieros_pct",
    "importancia": 0.0286
  },
  {
    "variable": "clasif_sbs_A",
    "importancia": 0.0258
  },
  {
    "variable": "clasif_sbs_C",
    "importancia": 0.022
  },
  {
    "variable": "nivel_ahorro_Muy bajo",
    "importancia": 0.0086
  },
  {
    "variable": "clasif_sbs_E",
    "importancia": 0.0085
  }
]
```

## Archivos generados
- Modelo: `C:\Users\USER\Desktop\ARCHIVOS_BOOTCAMP\Proyecto_Final\outputs\models\random_forest_mora.joblib`
- Probabilidades prueba: `C:\Users\USER\Desktop\ARCHIVOS_BOOTCAMP\Proyecto_Final\outputs\models\probabilidades_test_rf.csv`

## Uso
```python
import joblib
pipeline = joblib.load('outputs/models/...')
prob_impago = pipeline.predict_proba(X_nuevos)[:, 1]
```