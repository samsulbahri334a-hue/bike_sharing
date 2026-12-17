"""Pembuatan baris input dan prediksi."""
import pandas as pd
from .preprocessing import feature_columns

def make_input(season, year, month, holiday, weekday, workingday,
               weather, temp, atemp, humidity, windspeed):
    row = {
        "season": season, "yr": year, "mnth": month, "holiday": holiday,
        "weekday": weekday, "workingday": workingday, "weathersit": weather,
        "temp": temp, "atemp": atemp, "hum": humidity, "windspeed": windspeed
    }
    return pd.DataFrame([row])[feature_columns()]

def predict_count(model, row):
    return max(0, float(model.predict(row)[0]))
