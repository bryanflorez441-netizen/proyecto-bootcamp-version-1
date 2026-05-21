# Pronóstico de mora — Cartera consumo Colombia

Proyecto de scoring para estimar la probabilidad de impago en el sector financiero colombiano.

## Variable objetivo

- **`Mora`**: `0` = cliente al día, `1` = cliente en mora.

## Variable excluida

- **`atraso`**: no se usa para limpiar, graficar ni modelar (evita fuga de información con `Mora`).

## Ejecución

```powershell
pip install -r requirements.txt
python Main.py          # Pipeline completo
python Model_main.py    # Logística + Random Forest + comparación
```

## Salidas

- `Data/dataset_mora_colombia_100k_v3_clean.csv` — datos sin columna `atraso`
- `outputs/figures/` — gráficos EDA y modelo
  - `07_*` correlación **numéricas** vs Mora (Pearson)
  - `08_*` asociación **categóricas** vs Mora (Cramér's V)
  - `09_*` correlación por nivel de categoría
  - `10_*` tasa de mora por categoría
- `outputs/reports/` — informes Markdown
- `outputs/models/logistic_regression_mora.joblib` — regresión logística
- `outputs/models/random_forest_mora.joblib` — Random Forest
- `outputs/reports/informe_comparacion_modelos.md` — comparación de métricas
- Gráficos `17_*` y `18_*` — ROC y barras comparativas
