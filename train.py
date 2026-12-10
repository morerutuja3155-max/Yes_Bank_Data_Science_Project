from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_utils import load_stock_data, add_features, make_demo_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"
MODELS = ROOT / "models"

def save_eda(df):
    OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    summary = [
        f"Rows after cleaning: {len(df)}",
        f"Date range: {df.Date.min().date()} to {df.Date.max().date()}",
        f"Missing values by column:\n{df.isna().sum().to_string()}",
        f"Descriptive statistics:\n{df[['Open','High','Low','Close']].describe().round(3).to_string()}",
    ]
    (OUT / "eda_summary.txt").write_text("\n\n".join(summary), encoding="utf-8")
    plt.figure(figsize=(11, 5))
    plt.plot(df["Date"], df["Close"], linewidth=1.4)
    plt.title("Yes Bank – Historical Closing Price")
    plt.xlabel("Date"); plt.ylabel("Close price"); plt.tight_layout()
    plt.savefig(FIG / "closing_price_trend.png", dpi=150); plt.close()
    daily_return = df["Close"].pct_change().dropna()
    plt.figure(figsize=(9, 4))
    sns.histplot(daily_return, bins=40, kde=True)
    plt.title("Distribution of Daily Returns"); plt.xlabel("Daily return")
    plt.tight_layout(); plt.savefig(FIG / "daily_returns.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 5))
    sns.heatmap(df[["Open","High","Low","Close"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("OHLC Correlation"); plt.tight_layout()
    plt.savefig(FIG / "ohlc_correlation.png", dpi=150); plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "yes_bank_stock.csv"))
    parser.add_argument("--make-demo-data", action="store_true")
    args = parser.parse_args()
    if args.make_demo_data:
        raw = make_demo_data()
        raw.to_csv(ROOT / "data" / "synthetic_demo_data_DO_NOT_SUBMIT_AS_REAL.csv", index=False)
        data_path = ROOT / "data" / "synthetic_demo_data_DO_NOT_SUBMIT_AS_REAL.csv"
        print("WARNING: Using synthetic demo data, not actual Yes Bank data.")
        df = load_stock_data(data_path)
    else:
        df = load_stock_data(args.data)

    save_eda(df)
    engineered = add_features(df)
    feature_cols = [c for c in engineered.columns if c not in ("Date", "Target_Next_Close")]
    X = engineered[feature_cols]
    y = engineered["Target_Next_Close"]

    # Chronological holdout: earliest 80% for training, latest 20% for testing.
    split = int(len(engineered) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    candidates = {
        "Naive_Last_Close": DummyRegressor(strategy="constant", constant=float(y_train.iloc[-1])),
        "Linear_Regression": LinearRegression(),
        "Random_Forest": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient_Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.03, max_depth=2, random_state=42),
    }
    rows, fitted = [], {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": r2_score(y_test, pred)
        })
        fitted[name] = model
    metrics = pd.DataFrame(rows).sort_values("RMSE")
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    metrics.to_csv(OUT / "model_metrics.csv", index=False)
    best_name = metrics.iloc[0]["Model"]
    best = fitted[best_name]
    preds = best.predict(X_test)
    pd.DataFrame({
        "Date": engineered.loc[X_test.index, "Date"].values,
        "Actual_Next_Close": y_test.values,
        "Predicted_Next_Close": preds
    }).to_csv(OUT / "test_predictions.csv", index=False)
    joblib.dump({"model": best, "features": feature_cols}, MODELS / "best_model.joblib")
    metadata = {
        "best_model": best_name, "features": feature_cols,
        "target": "next available trading row Close",
        "training_rows": len(X_train), "testing_rows": len(X_test),
        "data_start": str(df.Date.min().date()), "data_end": str(df.Date.max().date())
    }
    (MODELS / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plt.figure(figsize=(11, 5))
    plt.plot(y_test.values, label="Actual", linewidth=1.5)
    plt.plot(preds, label="Predicted", linewidth=1.3)
    plt.title(f"Actual vs Predicted – {best_name}")
    plt.xlabel("Test observation"); plt.ylabel("Next close"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "actual_vs_predicted.png", dpi=150); plt.close()
    print("\nModel comparison:\n", metrics.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved model and results under {ROOT}")

if __name__ == "__main__":
    main()
