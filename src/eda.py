"""Helper ringkas untuk EDA dataset."""
import pandas as pd

def dataset_summary(df):
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "total_rentals": int(df["cnt"].sum()),
        "mean_rentals": float(df["cnt"].mean()),
        "median_rentals": float(df["cnt"].median()),
        "max_rentals": int(df["cnt"].max()),
    }

def data_quality(df):
    info = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": [str(t) for t in df.dtypes],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Unique": [int(df[c].nunique()) for c in df.columns]
    })
    return info
