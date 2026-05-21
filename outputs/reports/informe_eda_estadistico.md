# Informe: Morosidad cartera consumo — Colombia

> **Variable objetivo:** `Mora` (1=en mora, 0=al día).  
> **Excluida en todo el proyecto:** `atraso` (no se imputa ni modela).

## 1. Calidad de datos (antes de limpiar)
- Filas: **100300**
- Duplicados exactos: **292**

### Nulos por columna (crudo)
```json
{
  "mora": 5021,
  "atraso": 5010,
  "vivienda": 3974,
  "edad": 5016,
  "dias_lab": 5016,
  "exp_sf": 5011,
  "nivel_ahorro": 3982,
  "ingreso": 5015,
  "linea_sf": 5014,
  "deuda_sf": 5008,
  "score": 0,
  "zona": 4014,
  "clasif_sbs": 4007,
  "nivel_educ": 4013,
  "ciudad": 0,
  "estrato": 0,
  "sector_laboral": 0,
  "uso_productos_financieros_pct": 0
}
```

## 2. Limpieza aplicada
- Categóricas estandarizadas (mayúsculas, NONE, etc.)
- Duplicados eliminados: 300
- Filas sin Mora observada eliminadas: 5000 (no se usa atraso para completar la etiqueta)
- Columna 'atraso' eliminada del dataset limpio (solo se trabaja con Mora como objetivo)
- Predictores numéricos imputados con mediana
- Predictores categóricos imputados con moda
- Filas finales: **95000**
- Filas eliminadas: **5300**

## 3. Análisis exploratorio
- Tasa de mora: **16.72%**

### Balance de clases
```json
{
  "conteo": {
    "0": 79114,
    "1": 15886
  },
  "proporcion": {
    "0": 0.8327789473684211,
    "1": 0.16722105263157894
  },
  "tasa_mora_pct": 16.72
}
```

Gráficos en `outputs/figures/`.

## 4. Análisis estadístico

### Correlación con Mora (Pearson)
```json
{
  "score": -0.1534,
  "deuda_sf": 0.0335,
  "linea_sf": 0.0248,
  "ingreso": -0.0146,
  "dias_lab": -0.0135,
  "uso_productos_financieros_pct": 0.0121,
  "utilizacion_credito": 0.0097,
  "estrato": -0.0031,
  "exp_sf": -0.0016,
  "edad": 0.0
}
```

### Variables numéricas significativas (t-test, α=0.05)
- **edad**: p=9.93e-01, media no mora=46.02, media mora=46.02 — significativo: No
- **dias_lab**: p=3.63e-05, media no mora=1837.13, media mora=1797.41 — significativo: Sí
- **exp_sf**: p=6.20e-01, media no mora=8.11, media mora=8.09 — significativo: No
- **ingreso**: p=6.47e-06, media no mora=2897817.11, media mora=2832334.55 — significativo: Sí
- **linea_sf**: p=3.89e-14, media no mora=8215140.26, media mora=8569048.96 — significativo: Sí
- **deuda_sf**: p=2.66e-23, media no mora=3238629.46, media mora=3498150.57 — significativo: Sí
- **score**: p=0.00e+00, media no mora=655.68, media mora=618.78 — significativo: Sí
- **estrato**: p=3.38e-01, media no mora=2.74, media mora=2.73 — significativo: No
- **uso_productos_financieros_pct**: p=1.91e-04, media no mora=39.91, media mora=40.61 — significativo: Sí
- **utilizacion_credito**: p=2.50e-03, media no mora=0.41, media mora=0.42 — significativo: Sí

### Chi-cuadrado (categóricas vs Mora)
- **vivienda**: χ²=2.0441, p=3.60e-01 — significativo: No
- **nivel_ahorro**: χ²=62.402, p=2.82e-14 — significativo: Sí
- **zona**: χ²=43.2559, p=4.80e-11 — significativo: Sí
- **clasif_sbs**: χ²=143.2947, p=7.36e-31 — significativo: Sí
- **nivel_educ**: χ²=6.0428, p=1.10e-01 — significativo: No
- **ciudad**: χ²=9.0086, p=4.36e-01 — significativo: No
- **sector_laboral**: χ²=12.8872, p=1.68e-01 — significativo: No

## 5. Modelado
- Variable objetivo **Y = Mora**.
- La columna `atraso` no está en el dataset limpio.
- Dataset: `Data/dataset_mora_colombia_100k_v3_clean.csv`.
- Modelo: regresión logística en `outputs/models/`.