# Tutorial: building a same-day surplus router for vegetable farmers

You'll build the feature that, in our simulation, cut farmers' glut losses by about
**69%**. Each market morning it decides which trucks go to the trading post and which go
to pre-booked buyers (processors, cold storage, institutional buyers, LGU rescue buys).
Then it texts every farmer their route.

It's mostly **heuristics on top of one ML model**, the demand curve. There's no LLM.
The tutorial explains every design decision, so you can change them.

> Everything runs on a simulated Benguet market (`ml/synth.py`). The buyers are labelled
> DEMO. The numbers show how the method behaves; they aren't real-world results.

**What you'll learn**

1. Turning a fitted demand curve into an operational number: "tonnes the market can take today".
2. Why the trucks you *don't* see matter more than the ones you do.
3. Fairness as an explicit sort key.
4. Greedy allocation with capacities (a bin-packing flavour), and when greedy is good enough.
5. Splitting code into a **pure core** (`core/router.py`) and **glue** (`core/dispatch.py`), so the core is easy to test.
6. Proving a feature is worth building *before* building it, with a counterfactual simulation.

---

## 0. Run it first

```bash
pip install -r requirements.txt
python -m ml.train                       # trains the demand curve (and the forecasters)
streamlit run app.py                     # open "Trading Post Router", passcode lgu-demo
```

On that page:

1. Click **Seed demo buyers**.
2. Click **Simulate a glut morning**. This creates demo trucks totalling 1.2× what the market can absorb.
3. Click **Run the router**.

You'll see tonnes to market, routed and overflow, plus the expected price with and without
the router. On our run the price went from ₱15.6 to ₱18.5/kg, against a target of ₱18.4.

From the command line:

```bash
python -m channels.run_router 2026-12-02     # the 04:00 batch job
python -m pytest -q tests                     # 11 tests, 5 of them for the router
python -m experiments.coordinate             # which feature cuts losses most?
python -m experiments.coordinate sens        # how fragile is the 69%?
```

---

## 1. Why this feature (and not a fancier one)

Before writing the router, we asked: *which single feature removes the most glut loss?*
We added policy hooks to the market simulator (`experiments/coordinate.py`) and compared
the options over 10 random seeds of 2019–2026. "Loss" means pesos farmers received below
break-even.

| Feature | Loss cut |
| --- | --- |
| Staggered-planting advice, 35% of farmers follow it | 22% |
| Move excess planting to an under-supplied crop, 35% follow it | 33% |
| Divert surplus, triggered by the 8-week glut forecast | 22–37% |
| **Same-day surplus router** (divert based on today's actual arrivals) | **69% (62–76%)** |
| Router + crop switching | 83% |

The lesson: **forecasts are the bottleneck, not the action.** Triggered by an 8-week
forecast, diversion misses about a third of gluts, and it sometimes diverts when there's no
glut. We checked 1- and 2-week forecasts too: they barely helped (they still catch at most
about two-thirds of gluts), because week-to-week price noise can't be predicted. But on the morning itself
you can *see* the trucks coming. Acting on observed arrivals removes the forecasting problem.

The 69% depends on things that aren't software:

| Buyer capacity (share of a normal week) | Buyers pay 60% of break-even | Buyers pay 85% |
| --- | --- | --- |
| 10% | 32% | 39% |
| 15% | 43% | 52% |
| 25% | 57% | **69%** |

So the hard part of this project is signing up buyers. The code is the easy part.

---

## 2. The economics in one equation

`ml/models.py → DemandCurve` fits one regression per crop on weekly history:

```
log P = a + b·log S + c·log fuel + seasonal terms + December bump
```

`S` is the tonnes reaching the market that week (local arrivals plus imports), and `P` is
the farmgate price. The estimate of `b` for cabbage is **−1.76**, so 10% more cabbage
means roughly 16% lower price.

The router needs the question turned around: *how many tonnes can arrive while the price
stays at a target P\*?* Solve for S:

```
log S* = (log P* − rest) / b          where rest = a + c·log fuel + seasonal terms
```

That's `DemandCurve.clearing_supply()`. Its mirror, `price_at()`, goes the other way. A
test (`test_clearing_supply_inverts_price_at`) checks that one undoes the other.

> **Why a plain regression is defensible here.** Usually you can't regress price on
> quantity: both move together, so the estimate is biased. Vegetables are a lucky case,
> because supply was fixed 8–15 weeks earlier when the crop was planted. This week's price
> can't change this week's harvest.

---

## 3. Step 1: how many tonnes can the market take today?

`core/router.py → market_capacity_today()`:

```python
target   = breakeven * margin                                 # 16.72 * 1.10 = ₱18.39
weekly   = demand_curve.clearing_supply(crop, day, fuel, target)   # 2,564 t/week
capacity = (weekly - imports_t_week) / 7 - undeclared_t       # 366 - 0 - 214 = 152 t today
```

Worked example: cabbage on 2 Dec 2026, simulated data.

| Line | Value | Why |
| --- | --- | --- |
| Break-even | ₱16.72/kg | Cost × (0.7 + 0.3 × fuel index) |
| Target, × 1.10 margin | ₱18.39/kg | The curve has error, so aim a little above break-even |
| Weekly clearing supply | 2,564 t | From the inverted demand curve |
| Per day | 366 t | La Trinidad trades every day |
| Minus imports | 0 t | 4-week average, divided by 7 |
| **Minus undeclared trucks** | **214 t** | See below |
| **Room for declared trucks** | **152 t** | What the router hands out |

### The bug that taught the most

The first version left out `undeclared_t`. It assumed the trucks farmers declared by SMS
were *all* the trucks. In testing, a late truck got a message saying "expect ~₱86,531/kg".
The router thought 3 tonnes was the whole day's supply.

In reality, only farmers using AniCast declare their trucks. The rest still drive to the
trading post. So we estimate them:

```python
# core/dispatch.py → context()
proj       = supply_projector.project(registry, crop, 1, as_of)   # tonnes expected this week
undeclared = proj.tonnes / 7 * (1 - coverage)                     # share NOT on AniCast
```

`coverage` (35% here) is the share of planting the registry captures. It's estimated
from history by comparing registry-predicted tonnes with actual arrivals (Model 1 in the
design doc). **General lesson: a coordination system that sees only part of the world
must model the part it can't see. Otherwise it over-allocates.**

---

## 4. Step 2: who gets a market slot (fairness)

A market slot is worth more than a buyer slot, because buyers pay less than the target
price. So deciding who gets routed is deciding who bears the cost of the glut. The router
makes that decision explicit in one function:

```python
def fairness_key(trip):
    return (trip.times_routed_30d, trip.declared_at, trip.trip_id)
```

Farmers routed least in the last 30 days go first, then first come, first served. We
considered four rules:

| Rule | Problem |
| --- | --- |
| First come, first served only | Rewards whoever texts earliest. Remote barangays lose every time. |
| Lottery | Fair on average, but a farmer can lose three days in a row. |
| Pro-rata (everyone sends 20% to buyers) | Fairest on paper, but one truck can't drive to two places. |
| **Rotation** (chosen) | Spreads the cost over time and keeps trucks whole. |

Then `assign_market()` does **first-fit**: walk the sorted list, and put each truck in the
market if it fits the remaining room. If a 6 t truck doesn't fit, a 2 t truck behind it
still might. Test: `test_fairness_rotates_market_slots`.

---

## 5. Step 3: which buyer

`assign_buyers()` is greedy:

1. Rank buyers by price, best-paying first. Each routed truck should get the best deal available.
2. Place the **biggest trucks first**. They're the hardest to fit, so they get first pick of the space.
3. Prefer **one buyer who can take the whole load** (one stop for the driver). Only if none can, split the load across buyers.
4. Anything no buyer can take becomes `market_overflow`. The truck still goes to market, but
   the farmer is told the price will be low. The system doesn't pretend it solved the problem.

Is greedy good enough? With a handful of buyers per crop, yes. Exercise 2 asks you to
replace it with a linear program and measure the difference.

Tests (`test_market_never_over_capacity_and_every_tonne_has_a_place`,
`test_best_paying_buyer_used_first`) check **invariants**, not exact outputs:

- The market is never over capacity.
- No buyer is over capacity.
- Every declared tonne ends up somewhere.

Invariant tests survive rewrites of the algorithm.

---

## 6. Step 4: the daily rhythm (glue code)

`core/dispatch.py` connects the pure router to the database, the market data and the messages.

```
evening / night   farmer texts  BIYAHE REPOLYO 3     -> declare_trip()  -> "route coming before 4AM"
04:00 (cron)      python -m channels.run_router       -> run_router(today): batch, fair, all crops
                  every farmer gets: "RUTA AniCast 02 Dec Repolyo: 4t -> DEMO Highland Cold Storage P15/kg"
after 04:00       late texts are routed one by one into the room that's left -> route_late_trip()
```

Why a batch at 04:00, and not routing each truck as it's declared? Fairness only works when
you can compare trucks. One by one, it degrades to first come, first served. Late trucks are
the exception, and they get whatever room is left.

New tables in `core/db.py`:

- `buyers`: booked capacity per crop per day, and the price paid.
- `trips`: declared truckloads.
- `routes`: where each trip went. A routed truck can be split across buyers.
- `router_runs`: marks that the batch ran, with the capacity and target it used.

Declaration rule: a text sent before 06:00 counts for *today's* market; later texts count
for tomorrow.

`BIYAHE` understands `3`, `3t`, `2500kg`, or `40 sako` (bags of about 25 kg). See
`_tonnes()` in `core/assistant.py`.

---

## 7. Exercises (in rough order of difficulty)

1. **Perishability first.** Pechay wilts in a day; potatoes keep for weeks. Give pechay
   trucks market priority across crops, or send potatoes to cold storage first. Where in
   `fairness_key` or `assign_buyers` does this go?
2. **Optimise instead of greedy.** Write the buyer allocation as a linear program
   (`scipy.optimize.linprog`): maximise Σ price × tonnes, subject to buyer capacities and
   truck sizes. Compare total farmer revenue with greedy on 1,000 random days. When does
   greedy lose?
3. **Learn the margin.** The fixed 1.10 margin covers demand-curve error. Use the
   regression's residual standard deviation to set the margin, so that P(price < break-even)
   is at most 10%.
4. **Distance.** Add buyer coordinates and the farmer's barangay. Rank buyers by net price
   after hauling cost.
5. **Gaming.** What if farmers under-declare tonnes to get market slots? Compare declared
   tonnes with trading-post scale tickets, and lower the rotation priority of farmers who
   under-declare repeatedly.
6. **Close the loop.** Feed the routed volumes back into `experiments/coordinate.py` as a
   policy, using the real router code instead of the simplified diversion rule. Does the
   69% hold?

---

## 8. Known limits

- The demand curve is weekly; the router uses one-seventh of a week. Daily demand varies more (weekends, ship days to Manila).
- The undeclared-truck estimate is only as good as the planting registry and the coverage estimate.
- Buyer prices and capacities are DEMO values. Real ones come from contracts with processors and cold-storage operators.
- `expected_prices()` treats today's volume as if it held all week: a simplification for display, not for decisions.
