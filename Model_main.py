"""
Entrena regresión logística y Random Forest, y compara resultados.
"""

from Funtions import (
    EXCLUDED_COL,
    TARGET_COL,
    ensure_dirs,
    load_clean_dataset,
    run_all_models,
    write_comparison_report,
    write_model_report,
)


def main() -> None:
    ensure_dirs()
    df = load_clean_dataset()
    if EXCLUDED_COL in df.columns:
        raise ValueError(f"Elimine '{EXCLUDED_COL}' del dataset limpio. Ejecute Main.py.")

    print(f"Registros: {len(df):,} | Objetivo: {TARGET_COL}")
    print("\nEntrenando modelos...")
    metrics_log, metrics_rf, comparacion = run_all_models(df)

    print("\n--- Comparación (prueba) ---")
    print(f"{'Métrica':<12} {'Logística':>12} {'Rand.Forest':>12} {'Mejor':>18}")
    for row in comparacion["tabla_comparacion"]:
        print(
            f"{row['metrica']:<12} {row['regresion_logistica']:>12.4f} "
            f"{row['random_forest']:>12.4f} {row['mejor']:>18}"
        )
    print(f"\nMejor modelo por AUC: {comparacion['mejor_modelo_auc']}")

    write_model_report(metrics_log)
    write_model_report(metrics_rf)
    print(f"Informe: {write_comparison_report(metrics_log, metrics_rf, comparacion)}")


if __name__ == "__main__":
    main()
