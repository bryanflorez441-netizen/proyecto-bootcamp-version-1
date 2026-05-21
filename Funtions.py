"""
Funciones para pronóstico de mora — cartera de consumo (sector financiero Colombia).
Carga, limpieza, EDA, análisis estadístico y regresión logística.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Rutas por defecto
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
RAW_FILE = DATA_DIR / "dataset_mora_colombia_100k_v3_dirty.csv"
CLEAN_FILE = DATA_DIR / "dataset_mora_colombia_100k_v3_clean.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
MODELS_DIR = OUTPUT_DIR / "models"

TARGET_COL = "Mora"
# No se usa en limpieza, EDA ni modelado (evita fuga de información con Mora)
EXCLUDED_COL = "atraso"

# Predictores numéricos del proyecto (sin atraso)
ANALYSIS_NUMERIC_COLS = [
    "edad",
    "dias_lab",
    "exp_sf",
    "ingreso",
    "linea_sf",
    "deuda_sf",
    "score",
    "estrato",
    "uso_productos_financieros_pct",
]

MODEL_NUMERIC_COLS = ANALYSIS_NUMERIC_COLS + ["utilizacion_credito"]
CATEGORICAL_COLS = [
    "vivienda",
    "nivel_ahorro",
    "zona",
    "clasif_sbs",
    "nivel_educ",
    "ciudad",
    "sector_laboral",
]

CAT_NORMALIZE_MAP = {
    "vivienda": {
        "ARRIENDO": "Arriendo",
        "PROPIA": "Propia",
        "FAMILIAR": "Familiar",
        "NONE": np.nan,
        "none": np.nan,
        "": np.nan,
    },
    "nivel_ahorro": {
        "BAJO": "Bajo",
        "MEDIO": "Medio",
        "ALTO": "Alto",
        "NONE": np.nan,
        "none": np.nan,
        "": np.nan,
    },
}


def ensure_dirs() -> None:
    """Crea carpetas de salida si no existen."""
    for path in (FIGURES_DIR, REPORTS_DIR, DATA_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_clean_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Carga el dataset ya limpio."""
    path = Path(path) if path else CLEAN_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset limpio: {path}. Ejecute primero la limpieza."
        )
    return pd.read_csv(path, encoding="utf-8")


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Carga el CSV crudo con codificación UTF-8."""
    path = Path(path) if path else RAW_FILE
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {path}")
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = [c.strip() for c in df.columns]
    return df


def _normalize_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Estandariza mayúsculas y valores erróneos en categóricas."""
    out = df.copy()
    for col, mapping in CAT_NORMALIZE_MAP.items():
        if col in out.columns:
            out[col] = out[col].replace(mapping)
            out[col] = out[col].astype("string")
            valid = out[col].dropna().unique()
            for val in valid:
                if isinstance(val, str) and val not in ("nan",):
                    out.loc[out[col] == val, col] = val.strip().title() if col != "nivel_ahorro" else val.strip().capitalize()
            if col == "nivel_ahorro":
                out[col] = out[col].replace(
                    {"bajo": "Bajo", "medio": "Medio", "alto": "Alto"}
                )

    for col in ("zona", "clasif_sbs", "nivel_educ", "sector_laboral", "ciudad"):
        if col in out.columns:
            out[col] = out[col].replace({"NONE": np.nan, "none": np.nan, "": np.nan})
            if col in ("zona", "nivel_educ", "sector_laboral"):
                out[col] = out[col].astype("string")

    if "vivienda" in out.columns:
        title_map = {"Arriendo": "Arriendo", "Propia": "Propia", "Familiar": "Familiar"}
        out["vivienda"] = out["vivienda"].map(
            lambda x: title_map.get(str(x).title(), x) if pd.notna(x) else x
        )

    return out


def audit_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Genera un inventario de problemas de calidad antes de limpiar."""
    report: dict[str, Any] = {
        "filas": len(df),
        "columnas": list(df.columns),
        "nulos_por_columna": df.isnull().sum().to_dict(),
        "duplicados_exactos": int(df.duplicated().sum()),
    }

    if "mora" in df.columns:
        report["mora_distribucion"] = df["mora"].value_counts(dropna=False).to_dict()
        report["mora_fuera_dominio"] = int(
            df["mora"].dropna().isin([0, 1, 0.0, 1.0]).sum() == len(df["mora"].dropna())
        )

    invalid_vivienda = []
    if "vivienda" in df.columns:
        valid = {"Arriendo", "Propia", "Familiar"}
        invalid_vivienda = (
            df["vivienda"].dropna().loc[~df["vivienda"].dropna().isin(valid)].unique().tolist()
        )
    report["vivienda_valores_invalidos"] = invalid_vivienda[:20]

    numeric_issues = {}
    audit_numeric = list(ANALYSIS_NUMERIC_COLS)
    if EXCLUDED_COL in df.columns:
        audit_numeric = [EXCLUDED_COL] + audit_numeric
    for col in audit_numeric:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        numeric_issues[col] = {
            "nulos": int(s.isna().sum()),
            "negativos": int((s < 0).sum()),
            "min": float(s.min()) if s.notna().any() else None,
            "max": float(s.max()) if s.notna().any() else None,
        }
    report["variables_numericas"] = numeric_issues
    report["columna_excluida_del_analisis"] = EXCLUDED_COL

    if "estrato" in df.columns:
        report["estrato_invalido"] = int((~df["estrato"].isin(range(1, 7))).sum())

    return report


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Limpia nulos, errores y duplicados.
    Reglas principales:
    - Variable objetivo única: Mora (sin usar atraso).
    - Elimina filas sin Mora observada.
    - Elimina la columna atraso del dataset limpio.
    - Imputa predictores numéricos (mediana) y categóricas (moda).
    """
    log: dict[str, Any] = {"pasos": [], "variable_objetivo": TARGET_COL}
    n0 = len(df)
    out = df.copy()

    out = _normalize_categoricals(out)
    log["pasos"].append("Categóricas estandarizadas (mayúsculas, NONE, etc.)")

    dup = out.duplicated().sum()
    out = out.drop_duplicates().reset_index(drop=True)
    log["pasos"].append(f"Duplicados eliminados: {dup}")

    if "mora" in out.columns:
        before_drop = len(out)
        out = out[out["mora"].notna()].copy()
        n_sin_mora = before_drop - len(out)
        log["pasos"].append(
            f"Filas sin Mora observada eliminadas: {n_sin_mora} "
            "(no se usa atraso para completar la etiqueta)"
        )
        invalid = ~out["mora"].isin([0, 1, 0.0, 1.0])
        if invalid.any():
            out = out[~invalid].copy()
            log["pasos"].append(f"Filas con Mora inválida eliminadas: {int(invalid.sum())}")
        out[TARGET_COL] = out["mora"].astype(int)
        out = out.drop(columns=["mora"])

    if EXCLUDED_COL in out.columns:
        out = out.drop(columns=[EXCLUDED_COL])
        log["pasos"].append(
            f"Columna '{EXCLUDED_COL}' eliminada del dataset limpio "
            "(solo se trabaja con Mora como objetivo)"
        )

    for col in ANALYSIS_NUMERIC_COLS:
        if col not in out.columns:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if col == "edad":
            out.loc[(out[col] < 18) | (out[col] > 100), col] = np.nan
        if col == "uso_productos_financieros_pct":
            out.loc[(out[col] < 0) | (out[col] > 100), col] = np.nan
        if col == "score":
            out.loc[(out[col] < 300) | (out[col] > 900), col] = np.nan

    medians = {}
    for col in ANALYSIS_NUMERIC_COLS:
        if col not in out.columns:
            continue
        n_missing = int(out[col].isna().sum())
        if n_missing == 0:
            continue
        med = out[col].median()
        medians[col] = float(med)
        out[col] = out[col].fillna(med)
    log["medianas_imputacion"] = medians
    log["pasos"].append("Predictores numéricos imputados con mediana")

    modes = {}
    for col in CATEGORICAL_COLS:
        if col not in out.columns:
            continue
        n_missing = int(out[col].isna().sum())
        if n_missing == 0:
            continue
        mode_val = out[col].mode(dropna=True).iloc[0]
        modes[col] = str(mode_val)
        out[col] = out[col].fillna(mode_val)
    log["modas_imputacion"] = modes
    log["pasos"].append("Predictores categóricos imputados con moda")

    if "deuda_sf" in out.columns and "linea_sf" in out.columns:
        out["utilizacion_credito"] = (
            out["deuda_sf"] / out["linea_sf"].replace(0, np.nan)
        ).clip(0, 2)

    log["filas_iniciales"] = n0
    log["filas_finales"] = len(out)
    log["filas_eliminadas"] = n0 - len(out)
    log["columnas_finales"] = list(out.columns)

    return out, log


def save_clean_data(df: pd.DataFrame, path: Path | str | None = None) -> Path:
    path = Path(path) if path else CLEAN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def _save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=120, bbox_inches="tight")
    plt.close()


def _numeric_for_analysis(df: pd.DataFrame) -> list[str]:
    """Columnas numéricas para EDA/estadística (sin atraso)."""
    cols = [c for c in ANALYSIS_NUMERIC_COLS if c in df.columns]
    if "utilizacion_credito" in df.columns:
        cols.append("utilizacion_credito")
    return cols


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    """
    Asociación entre dos variables categóricas (0 a 1).
    Equivalente al módulo de correlación para variables nominales vs Mora binaria.
    """
    tabla = pd.crosstab(x, y)
    if tabla.size == 0 or min(tabla.shape) < 2:
        return 0.0
    chi2, _, _, _ = stats.chi2_contingency(tabla)
    n = tabla.values.sum()
    k = min(tabla.shape) - 1
    if n == 0 or k <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * k)))


def _association_categoricals_with_mora(df: pd.DataFrame) -> dict[str, Any]:
    """
    Mide asociación de cada categórica con Mora:
    - Cramér's V (por variable)
    - Correlación punto-biserial por nivel (one-hot vs Mora)
    """
    results: dict[str, Any] = {"cramers_v": {}, "por_nivel": []}

    y = df[TARGET_COL]
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        v = _cramers_v(df[col], y)
        tab = pd.crosstab(df[col], y)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        results["cramers_v"][col] = {
            "cramers_v": round(v, 4),
            "chi2": round(float(chi2), 4),
            "p_value": float(p),
            "significativo_5pct": bool(p < 0.05),
        }
        tasa = df.groupby(col, observed=True)[TARGET_COL].mean()
        for nivel, t in tasa.items():
            dummy = (df[col] == nivel).astype(int)
            n = int(dummy.sum())
            if n < 30:
                continue
            corr_nivel = float(dummy.corr(y))
            results["por_nivel"].append(
                {
                    "variable": col,
                    "nivel": str(nivel),
                    "correlacion_con_mora": round(corr_nivel, 4),
                    "tasa_mora_pct": round(100 * t, 2),
                    "n": n,
                }
            )

    return results


def run_eda(df: pd.DataFrame, df_raw: pd.DataFrame | None = None) -> dict[str, Any]:
    """Análisis exploratorio centrado en Mora (sin variable atraso)."""
    ensure_dirs()
    sns.set_theme(style="whitegrid", palette="muted")
    summary: dict[str, Any] = {"variable_objetivo": TARGET_COL, "excluida": EXCLUDED_COL}

    num_cols = _numeric_for_analysis(df)
    eda_cols = num_cols + [TARGET_COL]

    summary["dimensiones"] = {"filas": len(df), "columnas": len(df.columns)}
    summary["tipos"] = df.dtypes.astype(str).to_dict()
    summary["nulos_limpio"] = df.isnull().sum().to_dict()
    summary["describe_numerico"] = df[eda_cols].describe().to_dict()

    if TARGET_COL in df.columns:
        vc = df[TARGET_COL].value_counts(normalize=True)
        summary["balance_mora"] = {
            "conteo": df[TARGET_COL].value_counts().to_dict(),
            "proporcion": vc.to_dict(),
            "tasa_mora_pct": round(100 * vc.get(1, 0), 2),
        }

        fig, ax = plt.subplots(figsize=(6, 4))
        df[TARGET_COL].value_counts().sort_index().plot(
            kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"]
        )
        ax.set_title("Distribución de Mora (variable objetivo)")
        ax.set_xlabel("Mora (0=al día, 1=en mora)")
        ax.set_ylabel("Conteo")
        ax.set_xticklabels(["No mora", "Mora"], rotation=0)
        _save_fig("01_distribucion_mora.png")

    n_num = len(num_cols)
    nrows = int(np.ceil(n_num / 3)) or 1
    fig, axes = plt.subplots(nrows, 3, figsize=(14, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, col in enumerate(num_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], bins=40)
        axes[i].set_title(col)
    for j in range(len(num_cols), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(
        "Distribuciones de predictores numéricos (sin atraso)", y=1.02
    )
    _save_fig("02_histogramas_numericas.png")

    if TARGET_COL in df.columns:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        axes = axes.ravel()
        key_num = [
            c
            for c in [
                "ingreso",
                "score",
                "deuda_sf",
                "edad",
                "exp_sf",
                "dias_lab",
            ]
            if c in df.columns
        ][:6]
        for i, col in enumerate(key_num):
            sns.boxplot(data=df, x=TARGET_COL, y=col, ax=axes[i])
            axes[i].set_title(f"{col} por {TARGET_COL}")
            axes[i].set_xlabel(f"{TARGET_COL} (0=no, 1=sí)")
        for j in range(len(key_num), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle(f"Predictores numéricos vs {TARGET_COL}", y=1.02)
        _save_fig("03_boxplots_por_mora.png")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for i, col in enumerate(CATEGORICAL_COLS[:6]):
        if col not in df.columns:
            continue
        rates = df.groupby(col)[TARGET_COL].mean().sort_values(ascending=False).head(10)
        rates.plot(kind="barh", ax=axes[i], color="#3498db")
        axes[i].set_title(f"Tasa de mora por {col}")
        axes[i].set_xlabel("Proporción en mora")
    fig.suptitle("Tasa de mora por variables categóricas", y=1.02)
    _save_fig("04_tasa_mora_categoricas.png")

    if df_raw is not None and "mora" in df_raw.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        missing = df_raw.isnull().sum().sort_values(ascending=False)
        missing = missing[missing > 0]
        missing.plot(kind="barh", ax=ax, color="#95a5a6")
        ax.set_title("Valores nulos por columna (dataset crudo)")
        ax.set_xlabel("Cantidad")
        _save_fig("05_nulos_dataset_crudo.png")
        summary["nulos_crudo"] = df_raw.isnull().sum().to_dict()

    return summary


def run_statistical_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Correlaciones y tests respecto a Mora (sin incluir atraso)."""
    ensure_dirs()
    results: dict[str, Any] = {
        "variable_objetivo": TARGET_COL,
        "columna_excluida": EXCLUDED_COL,
    }

    num_cols = _numeric_for_analysis(df)
    # Mora primero: en la diagonal superior-izquierda queda Mora×Mora = 1.0
    ordered_cols = [TARGET_COL] + num_cols

    corr = df[ordered_cols].corr(method="pearson")
    results["matriz_correlacion"] = corr.round(4).to_dict()
    results["correlacion_con_mora"] = (
        corr[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False).round(4).to_dict()
    )

    n = len(corr)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax,
        square=True,
        linewidths=0.5,
        linecolor="white",
    )
    # Resaltar fila y columna de Mora (variable objetivo)
    ax.add_patch(
        plt.Rectangle((0, 0), n, 1, fill=False, edgecolor="#f39c12", lw=2.5, clip_on=False)
    )
    ax.add_patch(
        plt.Rectangle((0, 0), 1, n, fill=False, edgecolor="#f39c12", lw=2.5, clip_on=False)
    )
    ax.set_title(
        f"Matriz de correlación (Pearson)\n"
        f"Diagonal: autocorrelación = 1 — esquina superior: {TARGET_COL}",
        fontsize=12,
    )
    _save_fig("06_matriz_correlacion.png")

    skew = df[ordered_cols].skew().round(4)
    kurt = df[ordered_cols].kurtosis().round(4)
    results["asimetria"] = skew.to_dict()
    results["curtosis"] = kurt.to_dict()

    mora_0 = df[df[TARGET_COL] == 0]
    mora_1 = df[df[TARGET_COL] == 1]
    tests_numeric = {}
    for col in num_cols:
        t_stat, p_val = stats.ttest_ind(
            mora_0[col].dropna(), mora_1[col].dropna(), equal_var=False
        )
        tests_numeric[col] = {
            "media_no_mora": round(mora_0[col].mean(), 2),
            "media_mora": round(mora_1[col].mean(), 2),
            "t_statistic": round(float(t_stat), 4),
            "p_value": float(p_val),
            "significativo_5pct": bool(p_val < 0.05),
        }
    results["ttest_numericas_vs_mora"] = tests_numeric

    chi2_results = {}
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        tab = pd.crosstab(df[col], df[TARGET_COL])
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            continue
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        chi2_results[col] = {
            "chi2": round(float(chi2), 4),
            "p_value": float(p),
            "gl": int(dof),
            "significativo_5pct": bool(p < 0.05),
        }
    results["chi2_categoricas_vs_mora"] = chi2_results

    # --- Numéricas vs Mora (Pearson) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    corr_mora = corr[TARGET_COL].drop(TARGET_COL).sort_values()
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in corr_mora]
    corr_mora.plot(kind="barh", ax=ax, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Correlación Pearson — variables numéricas vs {TARGET_COL}")
    ax.set_xlabel("Coeficiente de Pearson")
    _save_fig("07_correlacion_numericas_mora.png")

    # --- Categóricas vs Mora (Cramér's V + correlación por nivel) ---
    cat_assoc = _association_categoricals_with_mora(df)
    results["asociacion_categoricas"] = cat_assoc

    cramers = pd.Series(
        {k: v["cramers_v"] for k, v in cat_assoc["cramers_v"].items()}
    ).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    cramers.plot(kind="barh", ax=ax, color="#9b59b6")
    ax.set_xlabel("Cramér's V (0 = sin asociación, 1 = máxima)")
    ax.set_title(
        f"Asociación de variables categóricas con {TARGET_COL}\n"
        "(equivalente a correlación para variables nominales)"
    )
    ax.set_xlim(0, max(0.15, cramers.max() * 1.2))
    _save_fig("08_asociacion_categoricas_mora.png")

    niveles_df = pd.DataFrame(cat_assoc["por_nivel"])
    if not niveles_df.empty:
        niveles_df = niveles_df.sort_values("correlacion_con_mora")
        top_n = min(25, len(niveles_df))
        plot_df = niveles_df.tail(top_n)
        etiquetas = [
            f"{r['variable']}: {r['nivel']}" for _, r in plot_df.iterrows()
        ]
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.28)))
        colors_n = [
            "#e74c3c" if v > 0 else "#3498db"
            for v in plot_df["correlacion_con_mora"]
        ]
        ax.barh(etiquetas, plot_df["correlacion_con_mora"], color=colors_n)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Correlación punto-biserial con Mora")
        ax.set_title(
            f"Correlación por categoría (top {top_n} niveles)\n"
            "Positivo = más asociado a mora | Negativo = más asociado a no mora"
        )
        _save_fig("09_correlacion_categoricas_por_nivel.png")

    rate_rows = []
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        for nivel, grp in df.groupby(col, observed=True):
            rate_rows.append(
                {
                    "variable": col,
                    "nivel": str(nivel),
                    "tasa_mora": grp[TARGET_COL].mean(),
                }
            )
    if rate_rows:
        rate_df = pd.DataFrame(rate_rows)
        fig, ax = plt.subplots(figsize=(12, 8))
        rate_df_sorted = rate_df.sort_values("tasa_mora", ascending=False).head(40)
        rate_df_sorted["etiqueta"] = (
            rate_df_sorted["variable"] + " | " + rate_df_sorted["nivel"]
        )
        sns.barplot(
            data=rate_df_sorted,
            y="etiqueta",
            x="tasa_mora",
            hue="variable",
            dodge=False,
            ax=ax,
            legend=False,
            palette="RdYlGn_r",
        )
        ax.axvline(df[TARGET_COL].mean(), color="black", linestyle="--", lw=1.5)
        ax.set_xlabel("Tasa de mora")
        ax.set_title(
            f"Tasa de {TARGET_COL}=1 por categoría (top 40 niveles)\n"
            "Línea = tasa promedio global"
        )
        _save_fig("10_tasa_mora_por_categoria.png")

    return results


def write_report(
    audit: dict,
    clean_log: dict,
    eda: dict,
    stats_results: dict,
    path: Path | None = None,
) -> Path:
    """Genera reporte Markdown consolidado."""
    path = path or REPORTS_DIR / "informe_eda_estadistico.md"
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Informe: Morosidad cartera consumo — Colombia",
        "",
        f"> **Variable objetivo:** `{TARGET_COL}` (1=en mora, 0=al día).  ",
        f"> **Excluida en todo el proyecto:** `{EXCLUDED_COL}` (no se imputa ni modela).",
        "",
        "## 1. Calidad de datos (antes de limpiar)",
        f"- Filas: **{audit.get('filas', 'N/A')}**",
        f"- Duplicados exactos: **{audit.get('duplicados_exactos', 'N/A')}**",
        "",
        "### Nulos por columna (crudo)",
        "```json",
        json.dumps(audit.get("nulos_por_columna", {}), indent=2, ensure_ascii=False),
        "```",
        "",
        "## 2. Limpieza aplicada",
    ]
    for paso in clean_log.get("pasos", []):
        lines.append(f"- {paso}")
    lines.extend(
        [
            f"- Filas finales: **{clean_log.get('filas_finales', 'N/A')}**",
            f"- Filas eliminadas: **{clean_log.get('filas_eliminadas', 'N/A')}**",
            "",
            "## 3. Análisis exploratorio",
            f"- Tasa de mora: **{eda.get('balance_mora', {}).get('tasa_mora_pct', 'N/A')}%**",
            "",
            "### Balance de clases",
            "```json",
            json.dumps(eda.get("balance_mora", {}), indent=2, ensure_ascii=False),
            "```",
            "",
            "Gráficos en `outputs/figures/`.",
            "",
            "## 4. Análisis estadístico",
            "",
            "### Correlación numéricas vs Mora (Pearson)",
            "```json",
            json.dumps(stats_results.get("correlacion_con_mora", {}), indent=2),
            "```",
            "",
            "### Asociación categóricas vs Mora (Cramér's V)",
            "Pearson no aplica a nominales; Cramér's V mide fuerza de asociación (0–1).",
            "Gráficos: `08_asociacion_categoricas_mora.png`, "
            "`09_correlacion_categoricas_por_nivel.png`, `10_tasa_mora_por_categoria.png`.",
            "",
            "```json",
            json.dumps(
                stats_results.get("asociacion_categoricas", {}).get("cramers_v", {}),
                indent=2,
                ensure_ascii=False,
            ),
            "```",
            "",
            "### Variables numéricas significativas (t-test, α=0.05)",
        ]
    )
    for col, info in stats_results.get("ttest_numericas_vs_mora", {}).items():
        sig = "Sí" if info.get("significativo_5pct") else "No"
        lines.append(
            f"- **{col}**: p={info['p_value']:.2e}, media no mora={info['media_no_mora']}, "
            f"media mora={info['media_mora']} — significativo: {sig}"
        )

    lines.extend(["", "### Chi-cuadrado (categóricas vs Mora)"])
    for col, info in stats_results.get("chi2_categoricas_vs_mora", {}).items():
        sig = "Sí" if info.get("significativo_5pct") else "No"
        lines.append(f"- **{col}**: χ²={info['chi2']}, p={info['p_value']:.2e} — significativo: {sig}")

    lines.extend(
        [
            "",
            "## 5. Modelado",
            f"- Variable objetivo **Y = {TARGET_COL}**.",
            f"- La columna `{EXCLUDED_COL}` no está en el dataset limpio.",
            "- Dataset: `Data/dataset_mora_colombia_100k_v3_clean.csv`.",
            "- Modelo: regresión logística en `outputs/models/`.",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Estadístico Kolmogorov-Smirnov entre buenos y malos."""
    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    grid = np.sort(np.unique(y_prob))
    ks = 0.0
    for t in grid:
        cdf_good = (good <= t).mean()
        cdf_bad = (bad <= t).mean()
        ks = max(ks, abs(cdf_bad - cdf_good))
    return float(ks)


def _build_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Predictores para el modelo: numéricas + categóricas (solo Mora como Y)."""
    numeric = [c for c in MODEL_NUMERIC_COLS if c in df.columns]
    categorical = [c for c in CATEGORICAL_COLS if c in df.columns]
    return numeric, categorical


def _get_feature_names(
    preprocessor: ColumnTransformer, numeric: list[str], categorical: list[str]
) -> list[str]:
    """Nombres de columnas tras el preprocesamiento."""
    ohe = preprocessor.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(categorical))
    return numeric + cat_names


def _prepare_model_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str], list[str], list[str]]:
    """Partición estratificada y listas de columnas (misma semilla para todos los modelos)."""
    numeric_cols, cat_cols = _build_feature_lists(df)
    feature_cols = numeric_cols + cat_cols
    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(int)
    return (
        *train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y),
        feature_cols,
        numeric_cols,
        cat_cols,
    )


def _build_preprocessor(numeric_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )


def _evaluate_predictions(
    y_train: pd.Series,
    y_test: pd.Series,
    y_prob_train: np.ndarray,
    y_prob_test: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Métricas comunes de clasificación en entrenamiento y prueba."""
    y_pred_test = (y_prob_test >= threshold).astype(int)
    auc_test = roc_auc_score(y_test, y_prob_test)
    auc_train = roc_auc_score(y_train, y_prob_train)
    return {
        "umbral_clasificacion": threshold,
        "auc_roc_train": round(auc_train, 4),
        "auc_roc_test": round(auc_test, 4),
        "gini_test": round(2 * auc_test - 1, 4),
        "ks_test": round(_ks_statistic(y_test.values, y_prob_test), 4),
        "accuracy_test": round(accuracy_score(y_test, y_pred_test), 4),
        "precision_test": round(
            precision_score(y_test, y_pred_test, zero_division=0), 4
        ),
        "recall_test": round(recall_score(y_test, y_pred_test, zero_division=0), 4),
        "f1_test": round(f1_score(y_test, y_pred_test, zero_division=0), 4),
        "matriz_confusion_test": confusion_matrix(y_test, y_pred_test).tolist(),
        "reporte_clasificacion_test": classification_report(
            y_test,
            y_pred_test,
            target_names=["No mora (0)", "Mora (1)"],
            output_dict=True,
        ),
        "y_pred_test": y_pred_test,
        "y_prob_test": y_prob_test,
    }


def run_logistic_regression(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Regresión logística para P(Mora=1).
    Usa únicamente Mora como variable dependiente; el dataset limpio no incluye atraso.
    """
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    if TARGET_COL not in df.columns:
        raise ValueError(f"El dataset debe contener la columna '{TARGET_COL}'.")

    X_train, X_test, y_train, y_test, feature_cols, numeric_cols, cat_cols = (
        _prepare_model_split(df, test_size, random_state)
    )
    preprocessor = _build_preprocessor(numeric_cols, cat_cols)

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
        solver="lbfgs",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_prob_test = pipeline.predict_proba(X_test)[:, 1]
    y_prob_train = pipeline.predict_proba(X_train)[:, 1]
    eval_metrics = _evaluate_predictions(
        y_train, y_test, y_prob_train, y_prob_test, threshold
    )
    y_pred_test = eval_metrics.pop("y_pred_test")
    y_prob_test = eval_metrics.pop("y_prob_test")
    auc_test = eval_metrics["auc_roc_test"]

    metrics = {
        "modelo": "Regresión logística",
        "variable_objetivo": TARGET_COL,
        "columna_excluida_proyecto": EXCLUDED_COL,
        "variables_predictoras": feature_cols,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "tasa_mora_train_pct": round(100 * y_train.mean(), 2),
        "tasa_mora_test_pct": round(100 * y_test.mean(), 2),
        **eval_metrics,
    }

    pre = pipeline.named_steps["preprocessor"]
    feat_names = _get_feature_names(pre, numeric_cols, cat_cols)
    coefs = pipeline.named_steps["classifier"].coef_[0]
    coef_df = (
        pd.DataFrame({"variable": feat_names, "coeficiente": coefs})
        .assign(odds_ratio=lambda d: np.exp(d["coeficiente"]))
        .sort_values("coeficiente", key=abs, ascending=False)
    )
    metrics["top_coeficientes"] = coef_df.head(15).round(4).to_dict(orient="records")

    model_path = MODELS_DIR / "logistic_regression_mora.joblib"
    joblib.dump(pipeline, model_path)
    metrics["modelo_guardado"] = str(model_path)

    prob_path = MODELS_DIR / "probabilidades_test.csv"
    pd.DataFrame(
        {
            "prob_impago": y_prob_test,
            "Mora_real": y_test.values,
            "Mora_predicha": y_pred_test,
        }
    ).to_csv(prob_path, index=False, encoding="utf-8")
    metrics["probabilidades_test_csv"] = str(prob_path)

    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob_test)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#2980b9", lw=2, label=f"AUC = {auc_test:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar")
    ax.set_xlabel("Tasa de falsos positivos (1 - especificidad)")
    ax.set_ylabel("Tasa de verdaderos positivos (sensibilidad)")
    ax.set_title(f"Curva ROC — Regresión logística ({TARGET_COL})")
    ax.legend(loc="lower right")
    _save_fig("11_curva_roc_logistica.png")

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: No mora", "Pred: Mora"],
        yticklabels=["Real: No mora", "Real: Mora"],
        ax=ax,
    )
    ax.set_title("Matriz de confusión (conjunto de prueba)")
    _save_fig("12_matriz_confusion_logistica.png")

    # Top coeficientes
    top = coef_df.head(12)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#e74c3c" if c > 0 else "#3498db" for c in top["coeficiente"]]
    ax.barh(top["variable"], top["coeficiente"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coeficiente (log-odds)")
    ax.set_title("Principales coeficientes — regresión logística")
    ax.invert_yaxis()
    _save_fig("13_coeficientes_logistica.png")

    # Distribución de probabilidad predicha
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        x=y_prob_test,
        hue=y_test,
        bins=50,
        kde=True,
        palette={0: "#2ecc71", 1: "#e74c3c"},
        hue_order=[0, 1],
        ax=ax,
        multiple="layer",
        alpha=0.5,
    )
    ax.set_xlabel("Probabilidad predicha de impago P(Mora=1)")
    ax.set_title("Distribución de probabilidades por clase real")
    ax.legend(title="Mora real", labels=["0 — No mora", "1 — Mora"])
    _save_fig("14_distribucion_probabilidades.png")

    return metrics


def run_random_forest(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    threshold: float = 0.5,
    n_estimators: int = 200,
) -> dict[str, Any]:
    """
    Random Forest para P(Mora=1).
    Misma partición y predictores que la regresión logística.
    """
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    if TARGET_COL not in df.columns:
        raise ValueError(f"El dataset debe contener la columna '{TARGET_COL}'.")

    X_train, X_test, y_train, y_test, feature_cols, numeric_cols, cat_cols = (
        _prepare_model_split(df, test_size, random_state)
    )
    preprocessor = _build_preprocessor(numeric_cols, cat_cols)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        max_depth=18,
        min_samples_leaf=30,
        min_samples_split=60,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_prob_test = pipeline.predict_proba(X_test)[:, 1]
    y_prob_train = pipeline.predict_proba(X_train)[:, 1]
    eval_metrics = _evaluate_predictions(
        y_train, y_test, y_prob_train, y_prob_test, threshold
    )
    y_pred_test = eval_metrics.pop("y_pred_test")
    y_prob_test = eval_metrics.pop("y_prob_test")
    auc_test = eval_metrics["auc_roc_test"]

    metrics = {
        "modelo": "Random Forest",
        "variable_objetivo": TARGET_COL,
        "columna_excluida_proyecto": EXCLUDED_COL,
        "variables_predictoras": feature_cols,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "tasa_mora_train_pct": round(100 * y_train.mean(), 2),
        "tasa_mora_test_pct": round(100 * y_test.mean(), 2),
        "n_estimators": n_estimators,
        **eval_metrics,
    }

    pre = pipeline.named_steps["preprocessor"]
    feat_names = _get_feature_names(pre, numeric_cols, cat_cols)
    importances = pipeline.named_steps["classifier"].feature_importances_
    imp_df = (
        pd.DataFrame({"variable": feat_names, "importancia": importances})
        .sort_values("importancia", ascending=False)
    )
    metrics["top_importancias"] = imp_df.head(15).round(4).to_dict(orient="records")

    model_path = MODELS_DIR / "random_forest_mora.joblib"
    joblib.dump(pipeline, model_path)
    metrics["modelo_guardado"] = str(model_path)

    prob_path = MODELS_DIR / "probabilidades_test_rf.csv"
    pd.DataFrame(
        {
            "prob_impago": y_prob_test,
            "Mora_real": y_test.values,
            "Mora_predicha": y_pred_test,
        }
    ).to_csv(prob_path, index=False, encoding="utf-8")
    metrics["probabilidades_test_csv"] = str(prob_path)

    fpr, tpr, _ = roc_curve(y_test, y_prob_test)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#27ae60", lw=2, label=f"AUC = {auc_test:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title(f"Curva ROC — Random Forest ({TARGET_COL})")
    ax.legend(loc="lower right")
    _save_fig("15_curva_roc_random_forest.png")

    top = imp_df.head(15)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["variable"], top["importancia"], color="#27ae60")
    ax.set_xlabel("Importancia (Gini)")
    ax.set_title("Importancia de variables — Random Forest")
    ax.invert_yaxis()
    _save_fig("16_importancia_random_forest.png")

    return metrics


def compare_models(
    metrics_logistic: dict[str, Any],
    metrics_rf: dict[str, Any],
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compara regresión logística vs Random Forest (métricas y gráficos)."""
    ensure_dirs()

    metric_keys = [
        ("auc_roc_test", "AUC-ROC"),
        ("gini_test", "Gini"),
        ("ks_test", "KS"),
        ("accuracy_test", "Accuracy"),
        ("precision_test", "Precision"),
        ("recall_test", "Recall"),
        ("f1_test", "F1"),
    ]
    comparacion = []
    for key, label in metric_keys:
        v_log = metrics_logistic.get(key, 0)
        v_rf = metrics_rf.get(key, 0)
        comparacion.append(
            {
                "metrica": label,
                "regresion_logistica": v_log,
                "random_forest": v_rf,
                "diferencia_rf_menos_logit": round(v_rf - v_log, 4),
                "mejor": "Random Forest"
                if v_rf > v_log
                else ("Regresión logística" if v_log > v_rf else "Empate"),
            }
        )

    mejor_auc = (
        "Random Forest"
        if metrics_rf["auc_roc_test"] > metrics_logistic["auc_roc_test"]
        else "Regresión logística"
    )

    # ROC superpuesta (mismos datos de prueba)
    _, X_test, _, y_test, _, _, _ = _prepare_model_split(df, test_size, random_state)

    pipe_log = joblib.load(metrics_logistic["modelo_guardado"])
    pipe_rf = joblib.load(metrics_rf["modelo_guardado"])
    prob_log = pipe_log.predict_proba(X_test)[:, 1]
    prob_rf = pipe_rf.predict_proba(X_test)[:, 1]

    fpr_log, tpr_log, _ = roc_curve(y_test, prob_log)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, prob_rf)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        fpr_log,
        tpr_log,
        color="#2980b9",
        lw=2,
        label=f"Logística (AUC={metrics_logistic['auc_roc_test']:.4f})",
    )
    ax.plot(
        fpr_rf,
        tpr_rf,
        color="#27ae60",
        lw=2,
        label=f"Random Forest (AUC={metrics_rf['auc_roc_test']:.4f})",
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title(f"Comparación de modelos — {TARGET_COL}")
    ax.legend(loc="lower right")
    _save_fig("17_comparacion_roc_modelos.png")

    comp_df = pd.DataFrame(comparacion)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comp_df))
    w = 0.35
    ax.bar(x - w / 2, comp_df["regresion_logistica"], w, label="Regresión logística", color="#2980b9")
    ax.bar(x + w / 2, comp_df["random_forest"], w, label="Random Forest", color="#27ae60")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["metrica"], rotation=25, ha="right")
    ax.set_title("Métricas en conjunto de prueba — comparación")
    ax.legend()
    ax.set_ylabel("Valor")
    _save_fig("18_comparacion_metricas_modelos.png")

    result = {
        "tabla_comparacion": comparacion,
        "mejor_modelo_auc": mejor_auc,
        "auc_logistica": metrics_logistic["auc_roc_test"],
        "auc_random_forest": metrics_rf["auc_roc_test"],
    }
    return result


def write_comparison_report(
    metrics_logistic: dict[str, Any],
    metrics_rf: dict[str, Any],
    comparacion: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """Informe comparativo entre modelos."""
    path = path or REPORTS_DIR / "informe_comparacion_modelos.md"
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Comparación de modelos: Regresión logística vs Random Forest",
        "",
        f"**Variable objetivo:** `{TARGET_COL}` | **Excluida:** `{EXCLUDED_COL}`",
        "",
        "## Resumen",
        f"- **Mejor AUC-ROC en prueba:** {comparacion.get('mejor_modelo_auc', 'N/A')}",
        f"- AUC Regresión logística: **{comparacion.get('auc_logistica', 'N/A')}**",
        f"- AUC Random Forest: **{comparacion.get('auc_random_forest', 'N/A')}**",
        "",
        "Misma partición 80/20 estratificada y mismos predictores.",
        "",
        "## Tabla de métricas (prueba)",
        "",
        "| Métrica | Regresión logística | Random Forest | Mejor |",
        "|---------|---------------------|---------------|-------|",
    ]
    for row in comparacion.get("tabla_comparacion", []):
        lines.append(
            f"| {row['metrica']} | {row['regresion_logistica']} | "
            f"{row['random_forest']} | {row['mejor']} |"
        )

    lines.extend(
        [
            "",
            "## Archivos",
            f"- Logística: `{metrics_logistic.get('modelo_guardado', '')}`",
            f"- Random Forest: `{metrics_rf.get('modelo_guardado', '')}`",
            "- Gráficos: `17_comparacion_roc_modelos.png`, `18_comparacion_metricas_modelos.png`",
            "- ROC individual: `11_*` (logística), `15_*` (RF)",
            "- Importancia RF: `16_importancia_random_forest.png`",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_all_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Entrena logística, Random Forest y genera comparación."""
    metrics_log = run_logistic_regression(df, test_size, random_state, threshold)
    metrics_rf = run_random_forest(df, test_size, random_state, threshold)
    comparacion = compare_models(metrics_log, metrics_rf, df, test_size, random_state)
    return metrics_log, metrics_rf, comparacion


def write_model_report(metrics: dict[str, Any], path: Path | None = None) -> Path:
    """Informe de un modelo (logística o Random Forest)."""
    nombre = metrics.get("modelo", "Modelo")
    slug = "logistico" if "logística" in nombre.lower() or "logistica" in nombre.lower() else "random_forest"
    path = path or REPORTS_DIR / f"informe_modelo_{slug}.md"
    path.parent.mkdir(parents=True, exist_ok=True)

    cm = metrics.get("matriz_confusion_test", [[0, 0], [0, 0]])
    lines = [
        f"# Modelo: {nombre} — Probabilidad de impago",
        "",
        "## Objetivo",
        f"Predecir **P({TARGET_COL}=1)** — probabilidad de que el cliente esté en mora.",
        "",
        "## Diseño del modelo",
        f"- Variable dependiente: **{TARGET_COL}** (0 = al día, 1 = en mora).",
        f"- **`{EXCLUDED_COL}`:** eliminada en la limpieza; no participa en EDA ni en el modelo.",
        f"- Predictores: {len(metrics.get('variables_predictoras', []))} variables "
        "(numéricas estandarizadas + categóricas codificadas one-hot).",
        f"- Algoritmo: **{nombre}**.",
        f"- Partición: {metrics.get('n_train', 'N/A')} entrenamiento / "
        f"{metrics.get('n_test', 'N/A')} prueba (estratificada, 80/20).",
        "",
        "## Métricas (conjunto de prueba)",
        "",
        "| Métrica | Valor |",
        "|---------|-------|",
        f"| AUC-ROC | {metrics.get('auc_roc_test', 'N/A')} |",
        f"| Gini | {metrics.get('gini_test', 'N/A')} |",
        f"| KS | {metrics.get('ks_test', 'N/A')} |",
        f"| Accuracy | {metrics.get('accuracy_test', 'N/A')} |",
        f"| Precision (Mora) | {metrics.get('precision_test', 'N/A')} |",
        f"| Recall (Mora) | {metrics.get('recall_test', 'N/A')} |",
        f"| F1 (Mora) | {metrics.get('f1_test', 'N/A')} |",
        f"| AUC-ROC entrenamiento | {metrics.get('auc_roc_train', 'N/A')} |",
        "",
        "## Matriz de confusión (prueba)",
        "",
        "```",
        f"                 Pred 0    Pred 1",
        f"Real 0 (no mora)  {cm[0][0]:>6}    {cm[0][1]:>6}",
        f"Real 1 (mora)     {cm[1][0]:>6}    {cm[1][1]:>6}",
        "```",
        "",
    ]
    if metrics.get("top_coeficientes"):
        lines.extend(
            [
                "",
                "## Interpretación (coeficientes)",
                "- **Coeficiente > 0:** aumenta el log-odds de mora.",
                "- **Coeficiente < 0:** reduce la probabilidad de impago.",
                "",
                "### Principales coeficientes",
                "```json",
                json.dumps(metrics.get("top_coeficientes", []), indent=2, ensure_ascii=False),
                "```",
            ]
        )
    if metrics.get("top_importancias"):
        lines.extend(
            [
                "",
                "## Importancia de variables",
                "```json",
                json.dumps(metrics.get("top_importancias", []), indent=2, ensure_ascii=False),
                "```",
            ]
        )
    lines.extend(
        [
            "",
            "## Archivos generados",
            f"- Modelo: `{metrics.get('modelo_guardado', '')}`",
            f"- Probabilidades prueba: `{metrics.get('probabilidades_test_csv', '')}`",
            "",
            "## Uso",
            "```python",
            "import joblib",
            "pipeline = joblib.load('outputs/models/...')",
            "prob_impago = pipeline.predict_proba(X_nuevos)[:, 1]",
            "```",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
