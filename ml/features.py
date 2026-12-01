"""Turn weekly market + registry tables into model-ready rows.

One row = (crop, forecast origin week t, horizon h). Every feature uses only
information available at week t. tests/test_features.py enforces that.

The key idea: a crop harvested at week t+h was planted at week p = t+h-maturity.
If p <= t, the registry ALREADY tells us how much was planted, so we know
future supply before it arrives. That is the leading indicator nobody has today.
"""
import numpy as np
import pandas as pd

from core.crops import CROPS, CROP_KEYS, breakeven

FEATURES = [
    "crop_code", "log_price_now", "mom_4w", "log_lastyear_ratio", "log_be_gap",
    "proj_area_ratio", "planting_known", "imports_ratio_4w", "fuel_index",
    "rain_4w", "typhoon_4w", "tgt_woy_sin", "tgt_woy_cos",
]


def crop_frame(market: pd.DataFrame, planting: pd.DataFrame, crop: str) -> pd.DataFrame:
    m = market[market.crop == crop].set_index("week").sort_index()
    p = planting[planting.crop == crop].set_index("week").sort_index()
    return m.join(p[["area_registered_ha"]], how="left").fillna({"area_registered_ha": 0.0})


def make_features(df: pd.DataFrame, crop: str, h: int) -> pd.DataFrame:
    c = CROPS[crop]
    m = c.maturity_weeks
    out = pd.DataFrame(index=df.index)
    price = df["price"]
    reg = df["area_registered_ha"]

    out["crop"] = crop
    out["crop_code"] = CROP_KEYS.index(crop)
    out["horizon"] = h
    out["log_price_now"] = np.log(price / c.base_price)
    out["mom_4w"] = np.log(price / price.shift(1).rolling(4).mean())
    # Same target week last year (t+h-52 is in the past as long as h < 52).
    out["log_lastyear_ratio"] = np.log(price.shift(52 - h) / price)
    out["log_be_gap"] = np.log(price / breakeven(crop, 1.0) / (0.7 + 0.3 * df["fuel_index"]))

    # Registry signal: area planted at p = t+h-m, relative to the trailing-year average.
    # Ratio (not tonnes) so it works whatever share of farmers have registered.
    reg_norm = reg.rolling(52, min_periods=26).mean()
    if h <= m:
        lag = m - h                       # p = t - lag  (known at t)
        window = reg.shift(lag).rolling(3, center=False, min_periods=1).mean()  # p-2..p, smooths noise
        out["proj_area_ratio"] = window / reg_norm
        out["planting_known"] = 1.0
    else:                                  # planting hasn't happened yet: assume normal
        out["proj_area_ratio"] = 1.0
        out["planting_known"] = 0.0

    normal_arrivals = df["arrivals_t"].rolling(52, min_periods=26).mean()
    out["imports_ratio_4w"] = df["imports_t"].rolling(4).mean() / normal_arrivals
    out["fuel_index"] = df["fuel_index"]
    out["rain_4w"] = df["rain_mm"].rolling(4).sum()
    out["typhoon_4w"] = df["typhoon_loss"].rolling(4).max()
    tgt_week = df.index + pd.Timedelta(weeks=h)
    woy = tgt_week.isocalendar().week.to_numpy().astype(float)
    out["tgt_woy_sin"] = np.sin(2 * np.pi * woy / 52)
    out["tgt_woy_cos"] = np.cos(2 * np.pi * woy / 52)

    # Targets (NaN for the most recent h weeks -> those rows are what we forecast)
    fut_price = price.shift(-h)
    out["target_week"] = tgt_week
    out["y_logret"] = np.log(fut_price / price)
    out["future_price"] = fut_price
    be_future = c.cost_per_kg * (0.7 + 0.3 * df["fuel_index"].shift(-h))
    out["y_glut"] = (fut_price < be_future).astype(float).where(fut_price.notna())
    out["price_now"] = price
    out["seasonal_naive"] = price.shift(52 - h)     # baseline: same week last year
    return out.reset_index().rename(columns={"week": "origin_week"})


def build_dataset(market, planting, h: int) -> pd.DataFrame:
    frames = [make_features(crop_frame(market, planting, ck), ck, h) for ck in CROP_KEYS]
    return pd.concat(frames, ignore_index=True)
