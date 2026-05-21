# Modelo: Regresión logística — Probabilidad de impago

## Objetivo
Predecir **P(Mora=1)** — probabilidad de que el cliente esté en mora.

## Diseño del modelo
- Variable dependiente: **Mora** (0 = al día, 1 = en mora).
- **`atraso`:** eliminada en la limpieza; no participa en EDA ni en el modelo.
- Predictores: 17 variables (numéricas estandarizadas + categóricas codificadas one-hot).
- Algoritmo: **Regresión logística**.
- Partición: 76000 entrenamiento / 19000 prueba (estratificada, 80/20).

## Métricas (conjunto de prueba)

| Métrica | Valor |
|---------|-------|
| AUC-ROC | 0.6229 |
| Gini | 0.2458 |
| KS | 0.1956 |
| Accuracy | 0.5925 |
| Precision (Mora) | 0.2251 |
| Recall (Mora) | 0.5883 |
| F1 (Mora) | 0.3256 |
| AUC-ROC entrenamiento | 0.6248 |

## Matriz de confusión (prueba)

```
                 Pred 0    Pred 1
Real 0 (no mora)    9388      6435
Real 1 (mora)       1308      1869
```


## Interpretación (coeficientes)
- **Coeficiente > 0:** aumenta el log-odds de mora.
- **Coeficiente < 0:** reduce la probabilidad de impago.

### Principales coeficientes
```json
[
  {
    "variable": "score",
    "coeficiente": -0.3862,
    "odds_ratio": 0.6796
  },
  {
    "variable": "clasif_sbs_D",
    "coeficiente": 0.3013,
    "odds_ratio": 1.3516
  },
  {
    "variable": "clasif_sbs_B",
    "coeficiente": -0.1652,
    "odds_ratio": 0.8477
  },
  {
    "variable": "clasif_sbs_A",
    "coeficiente": -0.1505,
    "odds_ratio": 0.8602
  },
  {
    "variable": "deuda_sf",
    "coeficiente": 0.1168,
    "odds_ratio": 1.1239
  },
  {
    "variable": "nivel_ahorro_Bajo",
    "coeficiente": 0.1058,
    "odds_ratio": 1.1116
  },
  {
    "variable": "zona_Rural",
    "coeficiente": 0.0991,
    "odds_ratio": 1.1042
  },
  {
    "variable": "sector_laboral_Educación",
    "coeficiente": 0.0797,
    "odds_ratio": 1.0829
  },
  {
    "variable": "zona_Urbana",
    "coeficiente": -0.0634,
    "odds_ratio": 0.9385
  },
  {
    "variable": "ciudad_Manizales",
    "coeficiente": -0.0605,
    "odds_ratio": 0.9413
  },
  {
    "variable": "ciudad_Santa Marta",
    "coeficiente": 0.0576,
    "odds_ratio": 1.0593
  },
  {
    "variable": "sector_laboral_Independiente",
    "coeficiente": -0.0564,
    "odds_ratio": 0.9452
  },
  {
    "variable": "nivel_ahorro_Medio",
    "coeficiente": -0.0528,
    "odds_ratio": 0.9486
  },
  {
    "variable": "ciudad_Cúcuta",
    "coeficiente": 0.0507,
    "odds_ratio": 1.052
  },
  {
    "variable": "clasif_sbs_C",
    "coeficiente": 0.0501,
    "odds_ratio": 1.0514
  }
]
```

## Archivos generados
- Modelo: `C:\Users\USER\Desktop\ARCHIVOS_BOOTCAMP\Proyecto_Final\outputs\models\logistic_regression_mora.joblib`
- Probabilidades prueba: `C:\Users\USER\Desktop\ARCHIVOS_BOOTCAMP\Proyecto_Final\outputs\models\probabilidades_test.csv`

## Uso
```python
import joblib
pipeline = joblib.load('outputs/models/...')
prob_impago = pipeline.predict_proba(X_nuevos)[:, 1]
```