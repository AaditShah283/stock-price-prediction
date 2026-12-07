"""Compare next-session close predictions with a persistence baseline."""
import argparse
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_data(path):
    if path:
        data = pd.read_csv(path, parse_dates=["date"])[["date", "close", "volume"]]
    else:
        rng = np.random.default_rng(42)
        shocks = rng.normal(0.0002, 0.014, 1600)
        data = pd.DataFrame({
            "date": pd.bdate_range("2018-01-01", periods=len(shocks)),
            "close": 100 * np.exp(shocks.cumsum()),
            "volume": rng.integers(200_000, 2_000_000, len(shocks)),
        })
    data = data.sort_values("date")
    if (data.date.isna().any() or data.date.duplicated().any()
            or not np.isfinite(data[["close", "volume"]].to_numpy()).all()
            or (data.close <= 0).any() or (data.volume < 0).any()):
        raise ValueError("Use unique dates, positive closes, and nonnegative volumes.")
    with sqlite3.connect(":memory:") as db:
        data.to_sql("prices", db, index=False)
        return pd.read_sql_query("SELECT date, close, volume FROM prices ORDER BY date",
                                 db, parse_dates=["date"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="CSV with date, close, and volume columns")
    data = load_data(parser.parse_args().csv)
    returns = data.close.pct_change()
    features = pd.DataFrame({
        "daily_return": returns,
        "weekly_return": data.close.pct_change(5),
        "volatility": returns.rolling(20).std(),
        "relative_volume": data.volume / data.volume.rolling(20).mean().replace(0, np.nan),
    })
    features["close"] = data.close
    features["next_close"] = data.close.shift(-1)
    features["next_return"] = features.next_close / features.close - 1
    features = features.dropna()
    if len(features) < 40:
        raise ValueError("At least 40 usable observations are required after preprocessing.")
    split = int(len(features) * 0.8)
    train, test = features.iloc[:split - 1], features.iloc[split:]
    columns = ["daily_return", "weekly_return", "volatility", "relative_volume"]
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    model.fit(train[columns], train.next_return)
    model_close = test.close * (1 + model.predict(test[columns]))
    for name, predictions in {"Persistence baseline": test.close, "Ridge regression": model_close}.items():
        mae = mean_absolute_error(test.next_close, predictions)
        rmse = np.sqrt(mean_squared_error(test.next_close, predictions))
        print(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}")
    print(f"Training rows: {len(train)}; held-out rows: {len(test)}")


if __name__ == "__main__":
    main()
