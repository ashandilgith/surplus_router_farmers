"""Synthetic Benguet vegetable market, weekly, 2018 -> late 2026.

WHY SYNTHETIC: the real inputs (La Trinidad trading-post arrivals, PSA farmgate
prices, PAGASA weather) are not bundled with the prototype. This simulator
encodes the mechanisms the research describes so the models have something
realistic to learn, and so we can check whether they recover known truths:

  1. Herd planting ("cobweb"): when prices were high recently, everyone plants
     more of that crop -> a glut ~one maturity period later.
  2. Arrivals = what was planted `maturity` weeks ago x yield, minus typhoon losses.
  3. Price clears the market: P = base x (supply / demand)^(-FLEX) x fuel effect.
     FLEX = 1.8 means 10% oversupply -> ~16% lower price.
  4. Imports (mostly carrots) add supply shocks; Dec holidays add demand.
  5. Only a fraction of farmers use the registry, so "registered area" is a
     noisy, partial view of true planting.

Swap `generate()` for real loaders (see ml/data_sources.py notes in the doc) and
every downstream model keeps working, because they only use the output columns.
"""
import numpy as np
import pandas as pd

from core.crops import CROPS

FLEX = 1.8               # true price flexibility (inverse demand elasticity)
REGISTRY_COVERAGE = 0.35  # share of planted area that is logged in the registry
START, END = "2018-01-01", "2026-11-23"


def _fuel_index(weeks: pd.DatetimeIndex, rng) -> np.ndarray:
    """Random walk around 1.0 with the 2022 and 2026 fuel spikes."""
    f = np.ones(len(weeks))
    for i in range(1, len(weeks)):
        f[i] = f[i - 1] + rng.normal(0, 0.01) - 0.03 * (f[i - 1] - 1.0)
    y = weeks.year + weeks.dayofyear / 366
    f += 0.35 * np.exp(-((y - 2022.45) / 0.25) ** 2)   # 2022 spike
    f += 0.45 * np.exp(-((y - 2026.35) / 0.30) ** 2)   # 2026 spike (GMA, Mar-Apr 2026)
    return f


def generate(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(START, END, freq="W-MON")
    n = len(weeks)
    woy = weeks.isocalendar().week.to_numpy().astype(int)
    fuel = _fuel_index(weeks, rng)

    # Weather: weekly rain (mm) with a wet season Jun-Oct, plus typhoons.
    rain = np.clip(20 + 140 * np.exp(-((woy - 33) / 8.0) ** 2) + rng.gamma(2, 12, n), 0, None)
    typhoon = np.zeros(n)
    for yr in sorted(set(weeks.year)):
        idx = np.where((weeks.year == yr) & (woy >= 26) & (woy <= 46))[0]
        for e in rng.choice(idx, size=min(len(idx), rng.poisson(2.5)), replace=False):
            typhoon[e] = rng.uniform(0.15, 0.40)          # share of near-harvest crop lost
            rain[e] += rng.uniform(150, 400)

    market_rows, plant_rows = [], []
    for ck, c in CROPS.items():
        m = c.maturity_weeks
        base_supply = c.base_area_ha_week * c.yield_t_per_ha          # tonnes/week
        season_plant = 1 + 0.25 * np.cos(2 * np.pi * (woy - 44) / 52)  # more planting Oct-Mar
        # Demand: seasonal with a December bump and slow growth.
        holiday = np.where(woy >= 49, 0.20, 0.0) + np.where(woy <= 1, 0.15, 0.0)
        trend = 1 + 0.015 * (np.arange(n) / 52)
        demand = base_supply * (1 + holiday) * trend * np.exp(rng.normal(0, 0.04, n))
        demand *= 1 + 0.12 * np.cos(2 * np.pi * (woy - 44 - m) / 52)  # demand keeps pace with normal harvest season

        imports = np.zeros(n)
        n_shocks = 9 if ck == "carrot" else 3
        for s in rng.choice(np.arange(n - 8), size=n_shocks, replace=False):
            imports[s:s + rng.integers(4, 9)] += base_supply * rng.uniform(0.15, 0.45)

        area = np.zeros(n)
        arrivals = np.zeros(n)
        price = np.zeros(n)
        noise = 0.0
        plant_shock = 0.0
        for t in range(n):
            # 1) planting decision, reacting to recent prices (herd behaviour)
            if t >= 8:
                rel = np.mean(price[t - 8:t]) / c.base_price
                herd = np.clip(rel, 0.6, 1.8) ** 0.45
            else:
                herd = 1.0
            # Planting also moves for reasons prices can't reveal (seed/input supply,
            # weather windows, word of mouth): a persistent AR(1) shock.
            plant_shock = 0.7 * plant_shock + rng.normal(0, 0.10)
            area[t] = c.base_area_ha_week * season_plant[t] * herd * np.exp(plant_shock)
            # 2) arrivals from planting m weeks ago, minus typhoon damage
            planted = area[t - m] if t >= m else c.base_area_ha_week * season_plant[t]
            loss = max(typhoon[max(0, t - 2):t + 1].max(initial=0), 0)
            arrivals[t] = planted * c.yield_t_per_ha * (1 - loss) * rng.lognormal(0, 0.05)
            # 3) market-clearing price with AR(1) noise
            noise = 0.6 * noise + rng.normal(0, 0.07)
            supply = arrivals[t] + imports[t]
            price[t] = np.clip(c.base_price * (supply / demand[t]) ** (-FLEX)
                           * fuel[t] ** 0.35 * np.exp(noise), 2.0, 5 * c.base_price)

        registered = area * REGISTRY_COVERAGE * rng.lognormal(0, 0.10, n)
        market_rows.append(pd.DataFrame({
            "week": weeks, "crop": ck, "arrivals_t": arrivals.round(1), "imports_t": imports.round(1),
            "demand_t": demand.round(1), "price": price.round(2), "fuel_index": fuel.round(3),
            "rain_mm": rain.round(1), "typhoon_loss": typhoon.round(2)}))
        plant_rows.append(pd.DataFrame({
            "week": weeks, "crop": ck, "area_true_ha": area.round(2), "area_registered_ha": registered.round(2)}))

    return pd.concat(market_rows, ignore_index=True), pd.concat(plant_rows, ignore_index=True)


if __name__ == "__main__":
    mk, pl = generate()
    print(mk.groupby("crop")["price"].describe().round(1))
