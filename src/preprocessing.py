"""Fungsi pemuatan dan pembersihan dataset Bike Sharing."""
from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = [
    "instant", "dteday", "season", "yr", "mnth", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
    "casual", "registered", "cnt"
]

def load_data(path="day.csv"):
    """Muat CSV dan parsing tanggal format dataset (dd-mm-yyyy)."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_path}")
    df = pd.read_csv(data_path)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom dataset tidak lengkap: {missing_cols}")
    df["dteday"] = pd.to_datetime(df["dteday"], dayfirst=True, errors="coerce")
    return clean_data(df)

def clean_data(df):
    """Cleaning konservatif: parsing tanggal, duplikat, dan missing value."""
    data = df.copy()
    if "dteday" in data.columns and not pd.api.types.is_datetime64_any_dtype(data["dteday"]):
        data["dteday"] = pd.to_datetime(data["dteday"], dayfirst=True, errors="coerce")
    duplicate_count = int(data.duplicated().sum())
    if duplicate_count:
        data = data.drop_duplicates().copy()
    # Missing numerik diisi median kolom; missing kategori diisi modus.
    for col in data.columns:
        if data[col].isna().any():
            if pd.api.types.is_numeric_dtype(data[col]):
                data[col] = data[col].fillna(data[col].median())
            else:
                mode = data[col].mode(dropna=True)
                data[col] = data[col].fillna(mode.iloc[0] if not mode.empty else "Tidak diketahui")
    return data.reset_index(drop=True)

def feature_columns():
    """Fitur yang tersedia sebelum total penyewaan diketahui; cegah target leakage."""
    return [
        "season", "yr", "mnth", "holiday", "weekday", "workingday",
        "weathersit", "temp", "atemp", "hum", "windspeed"
    ]

def target_column():
    return "cnt"
