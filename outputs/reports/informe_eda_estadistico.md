# Informe: Morosidad cartera consumo — Colombia

> **Variable objetivo:** `Mora` (1=en mora, 0=al día).  
> **Excluida en todo el proyecto:** `atraso` (no se imputa ni modela).

## 1. Calidad de datos (antes de limpiar)
- Filas: **100000**
- Duplicados exactos: **0**

### Nulos por columna (crudo)
```json
{
  "mora": 2010,
  "atraso": 2058,
  "vivienda": 5034,
  "edad": 1959,
  "dias_lab": 1989,
  "exp_sf": 2099,
  "nivel_ahorro": 1440,
  "ingreso": 2041,
  "linea_sf": 6965,
  "deuda_sf": 0,
  "score": 0,
  "zona": 5465,
  "clasif_sbs": 1582,
  "nivel_educ": 4007,
  "ciudad": 0,
  "estrato": 0,
  "sector_laboral": 0,
  "uso_productos_financieros_pct": 0,
  "uso_tc_pct": 0,
  "consultas_6m": 0,
  "productos_financieros": 0
}
```

## 2. Limpieza aplicada
- Categóricas estandarizadas (mayúsculas, NONE, etc.)
- Duplicados eliminados: 0
- Filas sin Mora observada eliminadas: 2010 (no se usa atraso para completar la etiqueta)
- Columna 'atraso' eliminada del dataset limpio (solo se trabaja con Mora como objetivo)
- Predictores numéricos imputados con mediana
- Predictores categóricos imputados con moda
- Filas finales: **97990**
- Filas eliminadas: **2010**

## 3. Análisis exploratorio
- Tasa de mora: **37.96%**

### Balance de clases
```json
{
  "conteo": {
    "0": 60793,
    "1": 37197
  },
  "proporcion": {
    "0": 0.6204000408204919,
    "1": 0.3795999591795081
  },
  "tasa_mora_pct": 37.96
}
```

Gráficos en `outputs/figures/`.

## 4. Análisis estadístico

### Correlación numéricas vs Mora (Pearson)
```json
{
  "score": -0.2206,
  "utilizacion_credito": 0.2124,
  "exp_sf": -0.1307,
  "deuda_sf": 0.0995,
  "dias_lab": -0.0835,
  "edad": -0.0811,
  "ingreso": -0.0305,
  "estrato": -0.0248,
  "linea_sf": -0.0226,
  "uso_productos_financieros_pct": 0.0002
}
```

### Asociación categóricas vs Mora (Cramér's V)
Pearson no aplica a nominales; Cramér's V mide fuerza de asociación (0–1).
Gráficos: `08_asociacion_categoricas_mora.png`, `09_correlacion_categoricas_por_nivel.png`, `10_tasa_mora_por_categoria.png`.

```json
{
  "vivienda": {
    "cramers_v": 0.0077,
    "chi2": 5.8694,
    "p_value": 0.05314667303859668,
    "significativo_5pct": false
  },
  "nivel_ahorro": {
    "cramers_v": 0.0793,
    "chi2": 616.282,
    "p_value": 2.9757264163202236e-133,
    "significativo_5pct": true
  },
  "zona": {
    "cramers_v": 0.0029,
    "chi2": 0.7983,
    "p_value": 0.3716006495199303,
    "significativo_5pct": false
  },
  "clasif_sbs": {
    "cramers_v": 0.2333,
    "chi2": 5332.8665,
    "p_value": 0.0,
    "significativo_5pct": true
  },
  "nivel_educ": {
    "cramers_v": 0.011,
    "chi2": 11.8963,
    "p_value": 0.007746795508398863,
    "significativo_5pct": true
  },
  "ciudad": {
    "cramers_v": 0.0126,
    "chi2": 15.4714,
    "p_value": 0.07877594736139171,
    "significativo_5pct": false
  },
  "sector_laboral": {
    "cramers_v": 0.009,
    "chi2": 7.8515,
    "p_value": 0.5491830494827858,
    "significativo_5pct": false
  }
}
```

### Variables numéricas significativas (t-test, α=0.05)
- **edad**: p=1.55e-140, media no mora=38.96, media mora=37.06 — significativo: Sí
- **dias_lab**: p=7.22e-149, media no mora=5461.82, media mora=4950.46 — significativo: Sí
- **exp_sf**: p=0.00e+00, media no mora=4.97, media mora=3.8 — significativo: Sí
- **ingreso**: p=1.25e-21, media no mora=2817561.0, media mora=2746281.1 — significativo: Sí
- **linea_sf**: p=9.30e-13, media no mora=13010021.29, media mora=12475071.2 — significativo: Sí
- **deuda_sf**: p=2.47e-199, media no mora=6868096.33, media mora=8092792.27 — significativo: Sí
- **score**: p=0.00e+00, media no mora=663.5, media mora=627.61 — significativo: Sí
- **estrato**: p=7.08e-15, media no mora=3.03, media mora=2.97 — significativo: Sí
- **uso_productos_financieros_pct**: p=9.50e-01, media no mora=50.02, media mora=50.03 — significativo: No
- **utilizacion_credito**: p=0.00e+00, media no mora=0.61, media mora=0.75 — significativo: Sí

### Chi-cuadrado (categóricas vs Mora)
- **vivienda**: χ²=5.8694, p=5.31e-02 — significativo: No
- **nivel_ahorro**: χ²=616.282, p=2.98e-133 — significativo: Sí
- **zona**: χ²=0.7983, p=3.72e-01 — significativo: No
- **clasif_sbs**: χ²=5332.8665, p=0.00e+00 — significativo: Sí
- **nivel_educ**: χ²=11.8963, p=7.75e-03 — significativo: Sí
- **ciudad**: χ²=15.4714, p=7.88e-02 — significativo: No
- **sector_laboral**: χ²=7.8515, p=5.49e-01 — significativo: No

## 5. Modelado
- Variable objetivo **Y = Mora**.
- La columna `atraso` no está en el dataset limpio.
- Dataset: `Data/dataset_mora_colombia_100k_v3_clean.csv`.
- Modelo: regresión logística en `outputs/models/`.