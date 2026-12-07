# Financial Market Analysis and Stock Price Prediction

A next-session closing-price forecasting experiment. Python and SQLite prepare dated observations. Features include daily and weekly returns, rolling volatility, and relative trading volume. Ridge regression predicts the next return, which is converted to a closing price. A chronological holdout and a one-row gap keep the training target from overlapping the first holdout feature row.

## Run

```sh
python -m pip install -r requirements.txt
python main.py
python main.py --csv your_prices.csv
```

The default run generates synthetic prices and volumes. A custom single-symbol CSV must contain date, close, and volume columns, with a unique date per session.

| Model | MAE | RMSE |
|---|---:|---:|
| Persistence (next close equals current close) | 0.969 | 1.223 |
| Ridge regression | 0.976 | 1.233 |

On the synthetic holdout, persistence performed better. These results do not demonstrate an advantage on real markets.
