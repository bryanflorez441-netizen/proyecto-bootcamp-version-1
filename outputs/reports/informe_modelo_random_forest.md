# Modelo: Random Forest — Probabilidad de impago

## Objetivo
Predecir **P(Mora=1)** — probabilidad de que el cliente esté en mora.

## Diseño del modelo
- Variable dependiente: **Mora** (0 = al día, 1 = en mora).
- **`atraso`:** eliminada en la limpieza; no participa en EDA ni en el modelo.
- Predictores: 17 variables (numéricas estandarizadas + categóricas codificadas one-hot).
- Algoritmo: **Random Forest**.
- Partición: 76000 entrenamiento / 19000 prueba (estratificada, 80/20).

## Métricas (conjunto de prueba)

| Métrica | Valor |
|---------|-------|
| AUC-ROC | 0.6305 |
| Gini | 0.2609 |
| KS | 0.2124 |
| Accuracy | 0.7421 |
| Precision (Mora) | 0.2968 |
| Recall (Mora) | 0.3963 |
| F1 (Mora) | 0.3394 |
| AUC-ROC entrenamiento | 0.8428 |

## Matriz de confusión (prueba)

```
                 Pred 0    Pred 1
Real 0 (no mora)   12840      2983
Real 1 (mora)       1918      1259
```


## Importancia de variables
```json
[
  {
    "variable": "score",
    "importancia": 0.3294
  },
  {
    "variable": "deuda_sf",
    "importancia": 0.069
  },
  {
    "variable": "ingreso",
    "importancia": 0.0687
  },
  {
    "variable": "uso_productos_financieros_pct",
    "importancia": 0.0656
  },
  {
    "variable": "utilizacion_credito",
    "importancia": 0.0654
  },
  {
    "variable": "dias_lab",
    "importancia": 0.065
  },
  {
    "variable": "linea_sf",
    "importancia": 0.0637
  },
  {
    "variable": "exp_sf",
    "importancia": 0.0567
  },
  {
    "variable": "edad",
    "importancia": 0.0516
  },
  {
    "variable": "estrato",
    "importancia": 0.0196
  },
  {
    "variable": "vivienda_Arriendo",
    "importancia": 0.0091
  },
  {
    "variable": "nivel_ahorro_Bajo",
    "importancia": 0.0087
  },
  {
    "variable": "nivel_educ_Bachiller",
    "importancia": 0.0081
  },
  {
    "variable": "ciudad_Bogotá",
    "importancia": 0.0073
  },
  {
    "variable": "vivienda_Propia",
    "importancia": 0.0069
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