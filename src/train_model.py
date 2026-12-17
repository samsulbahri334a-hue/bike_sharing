"""Training dan evaluasi model regresi."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .preprocessing import feature_columns

MODEL_OPTIONS = ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor"]

def build_model(name, random_state=42, max_depth=12, n_estimators=200):
    if name == "Linear Regression":
        return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    if name == "Decision Tree Regressor":
        return DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    if name == "Random Forest Regressor":
        return RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                     random_state=random_state, n_jobs=-1)
    raise ValueError("Pilihan model tidak dikenali.")

def train_and_evaluate(df, model_name, test_size=0.2, random_state=42,
                       max_depth=12, n_estimators=200):
    X = df[feature_columns()].copy()
    y = df["cnt"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = build_model(model_name, random_state, max_depth, n_estimators)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, pred)),
        "MSE": float(mse),
        "RMSE": float(mse ** 0.5),
        "R²": float(r2_score(y_test, pred))
    }
    results = pd.DataFrame({"Aktual": y_test.values, "Prediksi": pred})
    results["Residual"] = results["Aktual"] - results["Prediksi"]
    return model, metrics, results, X_train, X_test, y_train, y_test

def save_model(model, path="models/model.pkl"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

def load_model(path="models/model.pkl"):
    return joblib.load(path)
