"""Which single feature cuts farmers' glut losses most?   python -m experiments.coordinate

All crops are simulated together, week by week, so a policy can move planting
between crops. Policies (adopters = share of farmers using AniCast):

  none      baseline
  stagger   adopters defer their share of above-normal planting by up to 4 weeks
  switch    adopters move their share of the excess to the crop with the most
            spare room this week (by its seasonal normal); deferred if none
  divert    no planting change; at harvest, up to `cap` of normal weekly supply
            per crop goes to processors/cold storage whenever price < break-even,
            paid at 85% of break-even
  switch+divert   both

Loss = pesos received below break-even (arrivals kg x max(0, BE - P)), plus the
15% haircut on diverted volume.
"""
import numpy as np
import pandas as pd

from core.crops import CROPS
from ml.synth import END, FLEX, START, _fuel_index

KEYS = list(CROPS)


def simulate(seed=7, policy="none", adopt=0.35, tol=0.05, max_wait=4, cap=0.25, pay=0.85, recall=1.0, fa=0.0):
    """cap: buyer capacity as share of a normal week's supply. pay: price buyers pay, share of break-even.
    recall: share of glut weeks the alert catches. fa: chance of a false alarm in a non-glut week
    (capacity is then sold at `pay` x break-even although the market would have paid more)."""
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 1000)
    weeks = pd.date_range(START, END, freq="W-MON")
    n = len(weeks)
    woy = weeks.isocalendar().week.to_numpy().astype(int)
    fuel = _fuel_index(weeks, rng)
    typhoon = np.zeros(n)
    for yr in sorted(set(weeks.year)):
        idx = np.where((weeks.year == yr) & (woy >= 26) & (woy <= 46))[0]
        for e in rng.choice(idx, size=min(len(idx), rng.poisson(2.5)), replace=False):
            typhoon[e] = rng.uniform(0.15, 0.40)
    season_plant = 1 + 0.25 * np.cos(2 * np.pi * (woy - 44) / 52)
    P = {}
    for ck, c in CROPS.items():
        m = c.maturity_weeks
        base_supply = c.base_area_ha_week * c.yield_t_per_ha
        holiday = np.where(woy >= 49, 0.20, 0.0) + np.where(woy <= 1, 0.15, 0.0)
        trend = 1 + 0.015 * (np.arange(n) / 52)
        demand = base_supply * (1 + holiday) * trend * np.exp(rng.normal(0, 0.04, n))
        demand *= 1 + 0.12 * np.cos(2 * np.pi * (woy - 44 - m) / 52)
        imports = np.zeros(n)
        for s in rng.choice(np.arange(n - 8), size=9 if ck == "carrot" else 3, replace=False):
            imports[s:s + rng.integers(4, 9)] += base_supply * rng.uniform(0.15, 0.45)
        P[ck] = dict(c=c, m=m, demand=demand, imports=imports, normal=c.base_area_ha_week * season_plant,
                     area=np.zeros(n), arrivals=np.zeros(n), sold=np.zeros(n), diverted=np.zeros(n),
                     price=np.zeros(n), shock_eps=rng.normal(0, 0.10, n), lg=rng.lognormal(0, 0.05, n),
                     noise_eps=rng.normal(0, 0.07, n), noise=0.0, shock=0.0, queue=[])
    do_switch = "switch" in policy
    do_stagger = policy == "stagger" or do_switch
    do_divert = "divert" in policy

    for t in range(n):
        want = {}
        for ck, d in P.items():
            c = d["c"]
            herd = np.clip(np.mean(d["price"][t - 8:t]) / c.base_price, 0.6, 1.8) ** 0.45 if t >= 8 else 1.0
            d["shock"] = 0.7 * d["shock"] + d["shock_eps"][t]
            want[ck] = c.base_area_ha_week * season_plant[t] * herd * np.exp(d["shock"])
        # release queues first
        plant = dict(want)
        if do_stagger:
            for ck, d in P.items():
                capn = d["normal"][t] * (1 + tol)
                kept = []
                for (t0, ha) in d["queue"]:
                    room = max(0.0, capn - plant[ck])
                    if t - t0 >= max_wait:
                        plant[ck] += ha
                    elif room > 0:
                        take = min(ha, room); plant[ck] += take
                        if ha - take > 1e-9: kept.append((t0, ha - take))
                    else:
                        kept.append((t0, ha))
                d["queue"] = kept
            # adopters' excess: switch to roomiest crop, else defer
            for ck, d in P.items():
                capn = d["normal"][t] * (1 + tol)
                excess = max(0.0, plant[ck] - capn)
                move = adopt * min(excess, want[ck])
                if move <= 0:
                    continue
                plant[ck] -= move
                if do_switch:
                    rooms = {k: P[k]["normal"][t] * (1 + tol) - plant[k] for k in KEYS if k != ck}
                    best = max(rooms, key=rooms.get)
                    if rooms[best] > 0:
                        take = min(move, rooms[best]); plant[best] += take; move -= take
                if move > 1e-9:
                    d["queue"].append((t, move))
        for ck, d in P.items():
            c, m = d["c"], d["m"]
            d["area"][t] = plant[ck]
            planted = d["area"][t - m] if t >= m else d["normal"][t]
            loss = typhoon[max(0, t - 2):t + 1].max(initial=0)
            arr = planted * c.yield_t_per_ha * (1 - loss) * d["lg"][t]
            d["arrivals"][t] = arr
            d["noise"] = 0.6 * d["noise"] + d["noise_eps"][t]
            pr = lambda s: np.clip(c.base_price * ((s + d["imports"][t]) / d["demand"][t]) ** (-FLEX)
                                   * fuel[t] ** 0.35 * np.exp(d["noise"]), 2.0, 5 * c.base_price)
            be = c.cost_per_kg * (0.7 + 0.3 * fuel[t])
            div = 0.0
            glut = pr(arr) < be
            if do_divert and glut and rng2.random() > recall:
                glut = False                                  # alert missed this glut
            elif do_divert and not glut and rng2.random() < fa:
                d["diverted"][t] = min(cap * c.base_area_ha_week * c.yield_t_per_ha, arr * 0.9)
                d["sold"][t] = arr - d["diverted"][t]
                d["price"][t] = pr(d["sold"][t])
                continue
            if do_divert and glut:
                maxdiv = cap * c.base_area_ha_week * c.yield_t_per_ha
                # divert just enough to reach break-even, up to capacity
                lo, hi = 0.0, min(maxdiv, arr * 0.9)
                for _ in range(30):
                    mid = (lo + hi) / 2
                    if pr(arr - mid) < be: lo = mid
                    else: hi = mid
                div = hi
            d["diverted"][t] = div
            d["sold"][t] = arr - div
            d["price"][t] = pr(arr - div)

    tot = {"loss_m": 0.0, "glut_weeks": 0, "profit_m": 0.0, "diverted_kt": 0.0}
    s = slice(52, n)
    for ck, d in P.items():
        c = d["c"]
        be = c.cost_per_kg * (0.7 + 0.3 * fuel)
        sold_kg, div_kg = d["sold"][s] * 1000, d["diverted"][s] * 1000
        tot["loss_m"] += float((sold_kg * np.maximum(0, be[s] - d["price"][s])).sum() + (div_kg * (1 - pay) * be[s]).sum()) / 1e6
        tot["glut_weeks"] += int((d["price"][s] < be[s] * 0.999).sum())
        tot["profit_m"] += float((sold_kg * (d["price"][s] - be[s])).sum() + (div_kg * -(1 - pay) * be[s]).sum()) / 1e6
        tot["diverted_kt"] += float(div_kg.sum() / 1e6)
    return tot


def sensitivity():
    # Backtest at 8 weeks: yellow-or-red recall 64%, red precision 61%, gluts ~11% of weeks
    fa_real = 0.64 * 0.11 * 0.39 / (0.61 * 0.89)
    rows = []
    for sd in range(10):
        base = simulate(sd, "none")["loss_m"]
        for cap in (0.10, 0.15, 0.25):
            for pay in (0.60, 0.85):
                for label, rec, fa in (("perfect", 1.0, 0.0), ("backtest", 0.64, fa_real)):
                    r = simulate(sd, "divert", cap=cap, pay=pay, recall=rec, fa=fa)
                    rows.append({"cap": cap, "pay": pay, "alerts": label, "loss_cut": 1 - r["loss_m"] / base,
                                 "diverted_kt_yr": r["diverted_kt"] / 7.9})
                r = simulate(sd, "switch+divert", adopt=0.35, cap=cap, pay=pay, recall=0.64, fa=fa_real)
                rows.append({"cap": cap, "pay": pay, "alerts": "backtest+switch35", "loss_cut": 1 - r["loss_m"] / base,
                             "diverted_kt_yr": r["diverted_kt"] / 7.9})
    df = pd.DataFrame(rows)
    print(df.groupby(["alerts", "cap", "pay"]).agg(loss_cut=("loss_cut", "mean"), lo=("loss_cut", "min"),
          hi=("loss_cut", "max"), kt_per_year=("diverted_kt_yr", "mean")).round(3).to_string())


if __name__ == "__main__":
    import sys
    if "sens" in sys.argv:
        sensitivity(); raise SystemExit
    rows = []
    for sd in range(10):
        base = simulate(sd, "none")
        for pol in ["stagger", "switch", "divert", "switch+divert"]:
            for adopt in [0.35, 0.5]:
                r = simulate(sd, pol, adopt=adopt)
                rows.append({"policy": pol, "adopt": adopt, "loss_cut": 1 - r["loss_m"] / base["loss_m"],
                             "glut_weeks_cut": 1 - r["glut_weeks"] / base["glut_weeks"],
                             "profit_change_m": r["profit_m"] - base["profit_m"],
                             "diverted_kt": r["diverted_kt"], "base_loss_m": base["loss_m"]})
    df = pd.DataFrame(rows)
    print(df.groupby(["policy", "adopt"]).agg(
        loss_cut=("loss_cut", "mean"), lo=("loss_cut", "min"), hi=("loss_cut", "max"),
        glut_weeks_cut=("glut_weeks_cut", "mean"), profit_change_m=("profit_change_m", "mean"),
        diverted_kt=("diverted_kt", "mean"), base_loss_m=("base_loss_m", "mean")).round(3).to_string())
