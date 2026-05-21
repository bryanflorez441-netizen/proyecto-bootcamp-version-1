import pandas as pd
import numpy as np

path = r"c:\Users\USER\Desktop\ARCHIVOS_BOOTCAMP\Proyecto_Final\Data\dataset_mora_colombia_100k_v3_dirty.csv"
df = pd.read_csv(path)

print("=== MORA ===")
print(df["mora"].value_counts(dropna=False))
print("\n=== DUPLICATES ===", df.duplicated().sum())
print("\n=== VIVIENDA unique ===")
print(df["vivienda"].value_counts(dropna=False))
print("\n=== NIVEL_AHORRO ===")
print(df["nivel_ahorro"].value_counts(dropna=False))
print("\n=== ZONA ===")
print(df["zona"].value_counts(dropna=False))
print("\n=== CLASIF_SBS ===")
print(df["clasif_sbs"].value_counts(dropna=False))
print("\n=== NIVEL_EDUC ===")
print(df["nivel_educ"].value_counts(dropna=False))
print("\n=== SECTOR_LABORAL ===")
print(df["sector_laboral"].value_counts(dropna=False))
print("\n=== CIUDAD sample typos ===")
vc = df["ciudad"].value_counts()
print("n cities:", len(vc))
print(vc.head(15))

num = [
    "edad",
    "dias_lab",
    "exp_sf",
    "ingreso",
    "linea_sf",
    "deuda_sf",
    "score",
    "estrato",
    "uso_productos_financieros_pct",
    "atraso",
]
print("\n=== NUMERIC RANGES ===")
for c in num:
    s = df[c]
    print(
        f"{c}: min={s.min()}, max={s.max()}, neg={(s < 0).sum()}, null={s.isna().sum()}"
    )

print("\n=== EDAD outliers ===")
print("under 18:", (df["edad"] < 18).sum())
print("over 100:", (df["edad"] > 100).sum())
print("\n=== ESTRATO invalid ===")
print(df[~df["estrato"].isin([1, 2, 3, 4, 5, 6])]["estrato"].value_counts())
