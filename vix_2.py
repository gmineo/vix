# -*- coding: utf-8 -*-
"""Colab-ready script: VIX/VVIX/SPX drawdown signals via ML.

Blocks are separated with clear comments to ease edits and experimentation.
"""

# %% [markdown]
# # 1) Setup & Dependencies
# - Install missing packages (uncomment in Colab if needed)

# !pip install -q yfinance scikit-learn xgboost

# %%
import warnings
from dataclasses import dataclass

import pandas as pd
import yfinance as yf

from sklearn.metrics import classification_report, f1_score
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

warnings.filterwarnings("ignore")


# %% [markdown]
# # 2) Parameters (modificabili facilmente)

# %%
@dataclass
class Config:
    years_back: int = 5
    spx_ticker: str = "^GSPC"
    vix_ticker: str = "^VIX"
    vvix_ticker: str = "^VVIX"
    local_max_window: int = 21  # ~1 trading month
    drawdown_threshold: float = -0.05
    ma_window: int = 31         # t-35 to t-5 inclusive (31 days)
    ma_shift: int = 5           # shift to end at t-5
    vix_range: tuple = (12.26, 14.58)
    vvix_range: tuple = (75.0, 100.0)
    test_size: float = 0.2
    random_state: int = 42


config = Config()


# %% [markdown]
# # 3) Download Data (Yahoo Finance)
# - Daily data for the last 5 years

# %%
end_date = pd.Timestamp.today().normalize()
start_date = end_date - pd.DateOffset(years=config.years_back)


def download_close(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    data = yf.download(ticker, start=start, end=end, progress=False)
    if data.empty:
        raise ValueError(f"No data for {ticker}.")
    series = data["Adj Close"].copy() if "Adj Close" in data.columns else data["Close"].copy()
    series.name = ticker
    return series


spx = download_close(config.spx_ticker, start_date, end_date)
vix = download_close(config.vix_ticker, start_date, end_date)
vvix = download_close(config.vvix_ticker, start_date, end_date)


# %% [markdown]
# # 4) Unify, Clean, Align
# - Merge into a single DataFrame with a datetime index

# %%
raw = pd.concat({"spx": spx, "vix": vix, "vvix": vvix}, axis=1)
data = raw.sort_index().dropna()


# %% [markdown]
# # 5) Identify Drawdown Signals (Target)
# - Drawdown >= 5% from the last month local max

# %%
rolling_max = data["spx"].rolling(window=config.local_max_window, min_periods=1).max()
drawdown = data["spx"] / rolling_max - 1.0

# Target: 1 when the drawdown from recent local max is <= -5%
data["target_drawdown_5pct"] = (drawdown <= config.drawdown_threshold).astype(int)


# %% [markdown]
# # 6) Feature Engineering
# - Daily % change of VIX and VVIX
# - Rolling mean of VIX/VVIX between t-35 and t-5 (shifted rolling window)

# %%
# Daily percentage changes
for col in ("vix", "vvix"):
    data[f"{col}_pct_change"] = data[col].pct_change()

# Rolling mean (t-35 to t-5) using shift and window
vix_ma = data["vix"].shift(config.ma_shift).rolling(window=config.ma_window).mean()
vvix_ma = data["vvix"].shift(config.ma_shift).rolling(window=config.ma_window).mean()

data["vix_ma_35_5"] = vix_ma
data["vvix_ma_35_5"] = vvix_ma

# Range indicators (optional but useful features)
data["vix_ma_in_range"] = vix_ma.between(*config.vix_range).astype(int)
data["vvix_ma_in_range"] = vvix_ma.between(*config.vvix_range).astype(int)


# %% [markdown]
# # 7) Prepare Features & Target
# - Explicit names for easy modifications

# %%
feature_cols = [
    "vix_pct_change",
    "vvix_pct_change",
    "vix_ma_35_5",
    "vvix_ma_35_5",
    "vix_ma_in_range",
    "vvix_ma_in_range",
]

target_col = "target_drawdown_5pct"

model_data = data[feature_cols + [target_col]].dropna()
X = model_data[feature_cols]
y = model_data[target_col]


# %% [markdown]
# # 8) Train/Test Split (time-ordered)
# - Avoid shuffling to preserve temporal structure

# %%
split_idx = int(len(model_data) * (1 - config.test_size))
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]


# %% [markdown]
# # 9) Model Training (Binary Classification)
# - Random Forest (baseline)
# - XGBoost (if available)

# %%
models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=400,
        max_depth=6,
        min_samples_leaf=5,
        random_state=config.random_state,
        class_weight="balanced",
    )
}

if XGBOOST_AVAILABLE:
    models["XGBoost"] = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=config.random_state,
    )


# %%
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results[name] = {
        "model": model,
        "report": classification_report(y_test, preds, output_dict=True),
        "f1": f1_score(y_test, preds, zero_division=0),
    }

# Select best model by overall F1 score
best_name = max(results, key=lambda k: results[k]["f1"])
best_model = results[best_name]["model"]


# %% [markdown]
# # 10) Generate Signals
# - Predict on the full dataset

# %%
all_preds = best_model.predict(X)
model_data["sell_signal"] = all_preds


# %% [markdown]
# # 11) Visualization
# - Plot S&P 500 and sell signals

# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 6))
plt.plot(data.index, data["spx"], label="S&P 500", color="steelblue")

signal_idx = model_data[model_data["sell_signal"] == 1].index
plt.scatter(
    signal_idx,
    data.loc[signal_idx, "spx"],
    color="red",
    marker="v",
    s=30,
    label="Sell Signal",
)

plt.title(f"S&P 500 with ML Sell Signals ({best_name})")
plt.xlabel("Date")
plt.ylabel("Index Level")
plt.legend()
plt.grid(True)
plt.show()


# %% [markdown]
# # 12) Output Summary

# %%
print("Best model:", best_name)
print("Classification report (test set):")
print(classification_report(y_test, best_model.predict(X_test)))

# Display signal dates
signal_dates = model_data[model_data["sell_signal"] == 1].index
print(f"Total sell signals: {len(signal_dates)}")
print("Sample signal dates:")
print(signal_dates[:10])
