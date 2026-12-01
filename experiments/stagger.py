"""Counterfactual: how much glut loss does a planting-slot coordinator remove?

Same simulated market as ml/synth.py, plus one policy hook in the planting step.
Policy "stagger": a share `adopt` of farmers use AniCast. When a week's planting
runs above the seasonal normal by more than `tol`, adopters' share of the excess
is deferred to the next week(s) that are below normal (max `max_wait` weeks).

Loss = pesos farmers receive below break-even: sum over weeks of
       arrivals (kg) x max(0, break-even - price).   Run: python -m experiments.stagger
"""
import numpy as np
import pandas as pd

from core.crops import CROPS
from ml.synth import END, FLEX, START, _fuel_index


def simulate(seed=7, policy=None, adopt=0.35, tol=0.05, max_wait=4):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(START, END, freq="W-MON")
    n = len(weeks)
    woy = weeks.isocalendar().week.to_numpy().astype(int)
    fuel = _fuel_index(weeks, rng)
    typhoon = np.zeros(n)
    for yr in sorted(set(weeks.year)):
        idx = np.where((weeks.year == yr) & (woy >= 26) & (woy <= 46))[0]
        for e in rng.choice(idx, size=min(len(idx), rng.poisson(2.5)), replace=False):
            typhoon[e] = rng.uniform(0.15, 0.40)
    out = {}
    for ck, c in CROPS.items():
        m = c.maturity_weeks
        base_supply = c.base_area_ha_week * c.yield_t_per_ha
        season_plant = 1 + 0.25 * np.cos(2 * np.pi * (woy - 44) / 52)
        normal = c.base_area_ha_week * season_plant
        holiday = np.where(woy >= 49, 0.20, 0.0) + np.where(woy <= 1, 0.15, 0.0)
        trend = 1 + 0.015 * (np.arange(n) / 52)
        demand = base_supply * (1 + holiday) * trend * np.exp(rng.normal(0, 0.04, n))
        demand *= 1 + 0.12 * np.cos(2 * np.pi * (woy - 44 - m) / 52)
        imports = np.zeros(n)
        for s in rng.choice(np.arange(n - 8), size=9 if ck == "carrot" else 3, replace=False):
            imports[s:s + rng.integers(4, 9)] += base_supply * rng.uniform(0.15, 0.45)

        area, arrivals, price = np.zeros(n), np.zeros(n), np.zeros(n)
        noise = shock = 0.0
        queue = []                                   # (week deferred, hectares)
        for t in range(n):
            herd = np.clip(np.mean(price[t - 8:t]) / c.base_price, 0.6, 1.8) ** 0.45 if t >= 8 else 1.0
            shock = 0.7 * shock + rng.normal(0, 0.10)
            want = c.base_area_ha_week * season_plant[t] * herd * np.exp(shock)
            if policy == "stagger":
                cap = normal[t] * (1 + tol)
                # release deferred plantings into spare capacity, oldest first; forced after max_wait
                planted_now = want
                kept = []
                for (t0, ha) in queue:
                    room = max(0.0, cap - planted_now)
                    if t - t0 >= max_wait:
                        planted_now += ha
                    elif room > 0:
                        take = min(ha, room)
                        planted_now += take
                        if ha - take > 1e-9:
                            kept.append((t0, ha - take))
                    else:
                        kept.append((t0, ha))
                queue = kept
                # adopters defer their share of any new excess
                excess = max(0.0, planted_now - cap)
                defer = adopt * min(excess, want)
                if defer > 0:
                    queue.append((t, defer))
                    planted_now -= defer
                area[t] = planted_now
            else:
                area[t] = want
            planted = area[t - m] if t >= m else normal[t]
            loss = typhoon[max(0, t - 2):t + 1].max(initial=0)
            arrivals[t] = planted * c.yield_t_per_ha * (1 - loss) * rng.lognormal(0, 0.05)
            noise = 0.6 * noise + rng.normal(0, 0.07)
            price[t] = np.clip(c.base_price * ((arrivals[t] + imports[t]) / demand[t]) ** (-FLEX)
                               * fuel[t] ** 0.35 * np.exp(noise), 2.0, 5 * c.base_price)
        be = c.cost_per_kg * (0.7 + 0.3 * fuel)
        s = slice(52, n)                             # skip warm-up year
        kg = arrivals[s] * 1000
        out[ck] = {
            "glut_loss_m": float((kg * np.maximum(0, be[s] - price[s])).sum() / 1e6),
            "glut_weeks": int((price[s] < be[s]).sum()),
            "profit_m": float((kg * (price[s] - be[s])).sum() / 1e6),
            "volume_kt": float(kg.sum() / 1e6),
            "price_cv": float(price[s].std() / price[s].mean()),
        }
    return out


def summarise(res):
    return {k: sum(r[k] for r in res.values()) for k in ["glut_loss_m", "glut_weeks", "profit_m", "volume_kt"]}


if __name__ == "__main__":
    seeds = range(10)
    rows = []
    for adopt in [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]:
        for sd in seeds:
            base = summarise(simulate(sd))
            pol = summarise(simulate(sd, "stagger", adopt=adopt))
            rows.append({"adopt": adopt, "seed": sd,
                         "loss_cut": 1 - pol["glut_loss_m"] / base["glut_loss_m"],
                         "glut_weeks_cut": 1 - pol["glut_weeks"] / base["glut_weeks"],
                         "profit_change_m": pol["profit_m"] - base["profit_m"],
                         "volume_change": pol["volume_kt"] / base["volume_kt"] - 1,
                         "base_loss_m": base["glut_loss_m"]})
    df = pd.DataFrame(rows)
    print(df.groupby("adopt").agg(loss_cut=("loss_cut", "mean"), lo=("loss_cut", "min"), hi=("loss_cut", "max"),
                                  glut_weeks_cut=("glut_weeks_cut", "mean"),
                                  profit_change_m=("profit_change_m", "mean"),
                                  volume_change=("volume_change", "mean"),
                                  base_loss_m=("base_loss_m", "mean")).round(3).to_string())
