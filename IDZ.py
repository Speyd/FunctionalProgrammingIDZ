from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Tuple, Optional
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import minmax_scale


@dataclass(frozen=True)
class DownloadConfig:
    tickers: List[str]
    start: str
    end: Optional[str] = None
    interval: str = "1d"
    auto_adjust: bool = True


@dataclass(frozen=True)
class DatasetConfig:
    window: int
    features: Tuple[str, ...]
    target: str



def download_prices(cfg: DownloadConfig) -> pd.DataFrame:
    data = yf.download(
        tickers=" ".join(cfg.tickers),
        start=cfg.start,
        end=cfg.end,
        interval=cfg.interval,
        auto_adjust=cfg.auto_adjust,
        progress=False,
    )

    if isinstance(data, pd.Series):
        data = data.to_frame()

    if "Adj Close" in data.columns:
        prices = data["Adj Close"].copy()
    elif "Close" in data.columns:
        prices = data["Close"].copy()
    else:
        if isinstance(data.columns, pd.MultiIndex):
            extracted = {
                t: data[t]["Adj Close"] if "Adj Close" in data[t].columns else data[t]["Close"]
                for t in data.columns.levels[0]
            }
            prices = pd.DataFrame(extracted)
        else:
            prices = data.copy()

    prices = prices.copy().rename(columns=str)

    return prices



def pure_dropna(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(axis=0, how="any").copy()


def pure_minmax_normalize(df: pd.DataFrame, feature_range: Tuple[float, float] = (0.0, 1.0)) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    scaled_values = minmax_scale(df.values, feature_range=feature_range)
    return pd.DataFrame(scaled_values, index=df.index, columns=df.columns)


def pure_describe(df: pd.DataFrame) -> pd.DataFrame:
    return df.describe().copy()



def _sliding_window_generator(values: np.ndarray, window: int) -> Iterator[np.ndarray]:
    if window <= 0:
        raise ValueError("window must be > 0")

    n = values.shape[0]
    for start in range(0, n - window + 1):
        end = start + window
        yield values[start:end]


def create_univariate_dataset(series: pd.Series, window: int) -> Tuple[np.ndarray, np.ndarray]:
    s_clean = series.dropna()
    arr = s_clean.values
    if arr.size <= window:
        return np.empty((0, window)), np.empty((0,))

    X = np.stack(list(_sliding_window_generator(arr, window))[:-1])

    all_windows = np.stack(list(_sliding_window_generator(arr, window + 1)))
    X = all_windows[:, :-1]
    y = all_windows[:, -1]
    return X.astype(float), y.astype(float)


def create_multivariate_dataset(df: pd.DataFrame, features: Iterable[str], target: str, window: int) -> Tuple[np.ndarray, np.ndarray]:

    cols = list(features) + [target]
    df_sel = df.loc[:, cols].dropna()

    arr = df_sel.values 
    n_features = len(features)
    if arr.shape[0] <= window:
        return np.empty((0, window, n_features)), np.empty((0,))

    total_window = window + 1
    windows = np.stack(list(_sliding_window_generator(arr, total_window)))
    X = windows[:, :-1, :n_features]
    y = windows[:, -1, n_features]
    return X.astype(float), y.astype(float)



def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:

    pct = df.pct_change()
    with np.errstate(divide="ignore", invalid="ignore"):
        logret = np.log1p(pct)

    logret = logret.replace([np.inf, -np.inf], np.nan)
    return logret



def example_pipeline():
    cfg = DownloadConfig(tickers=["AAPL", "MSFT", "GOOGL"], start="2015-01-01", end="2016-01-01", auto_adjust=True)
    print("Downloading prices for:", cfg.tickers)
    prices = download_prices(cfg)
    print("Raw prices head:\n", prices.head())

    cleaned = pure_dropna(prices)
    print(f"After dropna: {cleaned.shape[0]} rows remain")

    logret = compute_log_returns(cleaned).dropna()
    print("Log returns head:\n", logret.head())

    normalized = pure_minmax_normalize(logret)
    print("Normalized head:\n", normalized.head())

    desc = pure_describe(normalized)
    print("Descriptive stats:\n", desc)

    X_uni, y_uni = create_univariate_dataset(normalized["AAPL"], window=5)
    print("Univariate dataset shapes:", X_uni.shape, y_uni.shape)

    features = ("AAPL", "MSFT")
    X_multi, y_multi = create_multivariate_dataset(normalized, features=features, target="GOOGL", window=5)
    print("Multivariate dataset shapes:", X_multi.shape, y_multi.shape)


if __name__ == "__main__":
    example_pipeline()
