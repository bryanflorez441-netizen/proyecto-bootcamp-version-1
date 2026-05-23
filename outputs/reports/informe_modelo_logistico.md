# Modelo: Regresión logística — Probabilidad de impago

## Objetivo
Predecir **P(Mora=1)** — probabilidad de que el cliente esté en mora.

## Diseño del modelo
- Variable dependiente: **Mora** (0 = al día, 1 = en mora).
- **`atraso`:** eliminada en la limpieza; no participa en EDA ni en el modelo.
- Predictores: 17 variables (numéricas estandarizadas + categóricas codificadas one-hot).
- Algoritmo: **Regresión logística**.
- Partición: 78392 entrenamiento / 19598 prueba (estratificada, 80/20).

## Métricas (conjunto de prueba)

| Métrica | Valor |
|---------|-------|
| AUC-ROC | 0.7219 |
| Gini | 0.4437 |
| KS | 0.3291 |
| Accuracy | 0.6656 |
| Precision (Mora) | 0.5501 |
| Recall (Mora) | 0.6532 |
| F1 (Mora) | 0.5972 |
| AUC-ROC entrenamiento | 0.7199 |

## Matriz de confusión (prueba)

```
                 Pred 0    Pred 1
Real 0 (no mora)    8185      3974
Real 1 (mora)       2580      4859
```


## Interpretación (coeficientes)
- **Coeficiente > 0:** aumenta el log-odds de mora.
- **Coeficiente < 0:** reduce la probabilidad de impago.

### Principales coeficientes
```json
[
  {
    "variable": "clasif_sbs_A",
    "coeficiente": -0.7946,
    "odds_ratio": 0.4518
  },
  {
    "variable": "clasif_sbs_E",
    "coeficiente": 0.7844,
    "odds_ratio": 2.1911
  },
  {
    "variable": "deuda_sf",
    "coeficiente": 0.5739,
    "odds_ratio": 1.7751
  },
  {
    "variable": "linea_sf",
    "coeficiente": -0.4387,
    "odds_ratio": 0.6449
  },
  {
    "variable": "clasif_sbs_D",
    "coeficiente": 0.4189,
    "odds_ratio": 1.5203
  },
  {
    "variable": "clasif_sbs_B",
    "coeficiente": -0.4077,
    "odds_ratio": 0.6652
  },
  {
    "variable": "exp_sf",
    "coeficiente": -0.318,
    "odds_ratio": 0.7276
  },
  {
    "variable": "utilizacion_credito",
    "coeficiente": 0.286,
    "odds_ratio": 1.331
  },
  {
    "variable": "score",
    "coeficiente": -0.2313,
    "odds_ratio": 0.7935
  },
  {
    "variable": "nivel_ahorro_Alto",
    "coeficiente": -0.1851,
    "odds_ratio": 0.831
  },
  {
    "variable": "nivel_ahorro_Muy bajo",
    "coeficiente": 0.1824,
    "odds_ratio": 1.2001
  },
  {
    "variable": "dias_lab",
    "coeficiente": -0.1532,
    "odds_ratio": 0.858
  },
  {
    "variable": "ciudad_Pereira",
    "coeficiente": -0.0816,
    "odds_ratio": 0.9216
  },
  {
    "variable": "sector_laboral_Salud",
    "coeficiente": 0.0584,
    "odds_ratio": 1.0601
  },
  {
    "variable": "ciudad_Cúcuta",
    "coeficiente": 0.0425,
    "odds_ratio": 1.0434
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