from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = ["Date", "Open", "High", "Low", "Close"]

def load_stock_data(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Add the official CSV as data/yes_bank_stock.csv."
        )
    df = pd.read_csv(path)
    rename = {c: str(c).strip().title() for c in df.columns}
    df = df.rename(columns=rename)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    df = df[REQUIRED].copy()
    df["Date"] = pd.to_datetime(
    df["Date"].astype(str).str.strip(),
    format="%b-%y",
    errors="coerce"
    )
    for c in REQUIRED[1:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = df.dropna(subset=REQUIRED)
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    if len(df) < 40:
        raise ValueError("At least 40 valid daily rows are recommended for chronological modelling.")
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive.")
    return df

def add_features(df):
    out = df.copy()
    out["Return_1d"] = out["Close"].pct_change()
    out["Daily_Range"] = (out["High"] - out["Low"]) / out["Close"]
    out["Close_Open_Ratio"] = out["Close"] / out["Open"]
    for lag in (1, 2, 3, 5, 10):
        out[f"Close_Lag_{lag}"] = out["Close"].shift(lag)
        out[f"Return_Lag_{lag}"] = out["Return_1d"].shift(lag)
    for window in (3, 5, 10):
        out[f"Close_Roll_Mean_{window}"] = out["Close"].rolling(window).mean()
        out[f"Close_Roll_Std_{window}"] = out["Close"].rolling(window).std()
    # Target is next available trading row's closing price.
    out["Target_Next_Close"] = out["Close"].shift(-1)
    return out.dropna().reset_index(drop=True)

def make_demo_data(n=500, seed=7):
    """Synthetic software test data only; not actual Yes Bank observations."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    returns = rng.normal(0.0003, 0.018, n)
    close = 18 * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0, 0.006, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.012, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.012, n))
    return pd.DataFrame({"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close})
