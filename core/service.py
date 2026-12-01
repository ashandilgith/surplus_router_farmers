"""One place that answers every question the farmer-facing channels ask.

Web pages, SMS, Messenger and the voice line all call these functions, so
they always give the same numbers.
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from core import db
from core.config import HORIZONS, MODEL_DIR
from core.crops import CROPS, breakeven
from ml.features import crop_frame, make_features
from ml.models import alert_level


@lru_cache(maxsize=1)
def _bundle():
    path = MODEL_DIR / "anicast.joblib"
    if not path.exists():                      # first boot on a fresh server
        from ml import train
        train.main()
    return joblib.load(path)


@lru_cache(maxsize=1)
def _history():
    from ml.train import load_or_generate
    return load_or_generate()


def market() -> pd.DataFrame:
    return _history()[0]


def as_of() -> pd.Timestamp:
    return market().week.max()


def planting_with_live_registry() -> pd.DataFrame:
    """Historical registry + whatever farmers have logged in this app."""
    pl = _history()[1].copy()
    live = db.all_plantings()
    if live.empty:
        return pl
    live["week"] = pd.to_datetime(live.planted_on).dt.to_period("W-SUN").dt.start_time
    live["week"] = live["week"].clip(upper=as_of())
    add = live.groupby(["crop", "week"]).area_ha.sum().rename("live_ha").reset_index()
    pl = pl.merge(add, on=["crop", "week"], how="left").fillna({"live_ha": 0.0})
    pl["area_registered_ha"] += pl.pop("live_ha")
    return pl


def forecast(crop: str) -> pd.DataFrame:
    """P10/P50/P90 price and glut risk at 4, 8, 12 weeks for one crop."""
    b = _bundle()
    mk, pl = market(), planting_with_live_registry()
    rows = []
    for h in HORIZONS:
        ds = make_features(crop_frame(mk, pl, crop), crop, h)
        x = ds[ds.origin_week == as_of()]
        q = b["price"].predict(x, h).iloc[0]
        p = float(b["glut"].predict_proba(x, h)[0])
        fuel = float(x.fuel_index.iloc[0])
        rows.append({"horizon_weeks": h, "week": as_of() + pd.Timedelta(weeks=h),
                     "p10": q.p10, "p50": q.p50, "p90": q.p90, "glut_prob": p,
                     "level": alert_level(p), "breakeven": breakeven(crop, fuel)})
    return pd.DataFrame(rows)


@lru_cache(maxsize=8)
def _cached_all_forecasts(_stamp: int) -> dict:
    return {ck: forecast(ck) for ck in CROPS}


def all_forecasts() -> dict:
    # Re-compute when new plantings arrive (stamp = number of plantings).
    return _cached_all_forecasts(db.registry_stats()["plantings"])


def price_history(crop: str, weeks: int = 104) -> pd.DataFrame:
    m = market()
    return m[m.crop == crop].tail(weeks)[["week", "price", "arrivals_t"]]


def planting_advice() -> pd.DataFrame:
    """If you plant this week, what does the 12-week outlook look like per crop?"""
    rows = []
    for ck, f in all_forecasts().items():
        r = f[f.horizon_weeks == max(HORIZONS)].iloc[0]
        rows.append({"crop": ck, "name_en": CROPS[ck].name_en, "name_fil": CROPS[ck].name_fil,
                     "p50": r.p50, "p10": r.p10, "breakeven": r.breakeven,
                     "margin_p50": r.p50 - r.breakeven, "glut_prob": r.glut_prob, "level": r.level})
    return pd.DataFrame(rows).sort_values("margin_p50", ascending=False)


def harvest_outlook(crop: str, harvest_week) -> dict:
    """Forecast for a farmer's own harvest date (nearest horizon available)."""
    f = all_forecasts()[crop]
    weeks_out = max(1, round((pd.Timestamp(harvest_week) - as_of()).days / 7))
    h = min(HORIZONS, key=lambda x: abs(x - weeks_out))
    r = f[f.horizon_weeks == h].iloc[0].to_dict()
    r["weeks_out"] = weeks_out
    return r


SAFETY_MARGIN = 1.2   # aim for break-even +20%: covers selling costs and forecast error


def supply_outlook(crop: str, weeks_ahead: int = 12) -> pd.DataFrame:
    """Projected arrivals + tonnes to divert so the median price stays >= break-even x 1.2."""
    b = _bundle()
    out = b["supply"].project(planting_with_live_registry(), crop, weeks_ahead, as_of())
    f = all_forecasts()[crop].set_index("horizon_weeks")
    div = []
    for _, r in out.iterrows():
        h = min(HORIZONS, key=lambda x: abs(x - round((r.target_week - as_of()).days / 7)))
        div.append(b["demand"].diversion_needed(crop, r.tonnes, f.loc[h, "p50"], f.loc[h, "breakeven"] * SAFETY_MARGIN))
    out["divert_tonnes"] = np.round(div, 0)
    return out


def model_info() -> dict:
    b = _bundle()
    return {"trained_through": b["trained_through"], "flex": b["demand"].flex,
            "coverage": b["supply"].coverage}
