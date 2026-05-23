"""
Proyecto: Probabilidad de impago — cartera de consumo (Colombia)
Pipeline: carga → limpieza → EDA → estadística → modelos (logística + Random Forest)
"""

from Funtions import (
    EXCLUDED_COL,
    TARGET_COL,
    audit_data_quality,
    clean_dataset,
    ensure_dirs,
    load_dataset,
    run_all_models,
    run_eda,
    run_statistical_analysis,
    save_clean_data,
    write_comparison_report,
    write_model_report,
    write_report,
)


def main() -> None:
    ensure_dirs()

    print("=" * 60)
    print("PRONÓSTICO DE MORA — SECTOR FINANCIERO COLOMBIA")
    print(f"Objetivo: {TARGET_COL} | Excluida: {EXCLUDED_COL}")
    print("=" * 60)

    print("\n[1/7] Cargando dataset crudo...")
    df_raw = load_dataset()
    print(f"     Registros: {len(df_raw):,} | Columnas: {len(df_raw.columns)}")

    print("\n[2/7] Auditoría de calidad de datos...")
    audit = audit_data_quality(df_raw)
    print(f"     Duplicados: {audit['duplicados_exactos']:,}")
    print(f"     Nulos en 'mora': {audit['nulos_por_columna'].get('mora', 0):,}")

    print("\n[3/7] Limpieza e imputación...")
    df_clean, clean_log = clean_dataset(df_raw)
    clean_path = save_clean_data(df_clean)
    print(f"     Filas después de limpieza: {len(df_clean):,}")
    print(f"     Guardado en: {clean_path}")
    print(f"     Tasa mora: {100 * df_clean[TARGET_COL].mean():.2f}%")

    print("\n[4/7] Análisis exploratorio (EDA)...")
    eda_summary = run_eda(df_clean, df_raw=df_raw)
    print(f"     Balance: {eda_summary.get('balance_mora', {}).get('conteo', {})}")

    print("\n[5/7] Análisis estadístico...")
    stats_results = run_statistical_analysis(df_clean)
    report_path = write_report(audit, clean_log, eda_summary, stats_results)
    print(f"     Informe EDA: {report_path}")

    print(f"\n[6/7] Modelos: Regresión logística + Random Forest (Y={TARGET_COL})...")
    metrics_log, metrics_rf, comparacion = run_all_models(df_clean)

    print("\n     --- Regresión logística ---")
    print(f"     AUC-ROC: {metrics_log['auc_roc_test']} | F1: {metrics_log['f1_test']}")
    print("\n     --- Random Forest ---")
    print(f"     AUC-ROC: {metrics_rf['auc_roc_test']} | F1: {metrics_rf['f1_test']}")
    print(f"\n     Mejor modelo (AUC): {comparacion['mejor_modelo_auc']}")

    write_model_report(metrics_log)
    write_model_report(metrics_rf)
    comp_report = write_comparison_report(metrics_log, metrics_rf, comparacion)
    print(f"\n     Informe comparación: {comp_report}")
    print("\nPipeline completado.")


if __name__ == "__main__":
    main()

