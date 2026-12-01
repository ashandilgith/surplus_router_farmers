"""Same-day surplus router — the pure logic (no database, no web, no SMS).

Read this file top to bottom; docs/TUTORIAL_surplus_router.md walks through it.

THE IDEA IN ONE PARAGRAPH
Each market day, trucks head to the trading post. The demand curve tells us how
many tonnes the market can absorb while still paying a target price (break-even
x safety margin). That is today's MARKET CAPACITY. Trucks are given market slots
in a fair order until the capacity is used; the rest are ROUTED to buyers who
booked capacity in advance (processors, cold storage, institutional buyers, LGU
rescue buys), best-paying buyer first. If buyers run out, the leftover goes to
market anyway and we say so honestly: the price will drop.

Everything here is a plain function of its inputs, so it is easy to test and to
replay "what would the router have done on day X?".
"""
from dataclasses import dataclass, field
from datetime import datetime

TRADING_DAYS_PER_WEEK = 7      # La Trinidad trades every day
DEFAULT_MARGIN = 1.10          # aim 10% above break-even: the curve's estimate has error


# ---------------------------------------------------------------- inputs
@dataclass
class Trip:
    """One truckload a farmer has declared (e.g. by SMS: BIYAHE REPOLYO 3)."""
    trip_id: int
    farmer_key: str
    crop: str
    tonnes: float
    declared_at: datetime
    times_routed_30d: int = 0          # how often this farmer was sent to a buyer recently


@dataclass
class Buyer:
    """Capacity a buyer has booked for today, for one crop."""
    buyer_id: int
    name: str
    kind: str                          # processor | cold_storage | institutional | lgu_rescue
    crop: str
    capacity_t: float                  # tonnes they can take today
    price_per_kg: float


# ---------------------------------------------------------------- outputs
@dataclass
class Leg:
    destination: str                   # "market" | "buyer" | "market_overflow"
    tonnes: float
    buyer_id: int | None = None
    buyer_name: str | None = None
    price_per_kg: float | None = None  # buyer's price; market legs get the expected price later


@dataclass
class RoutePlan:
    crop: str
    capacity_t: float                  # what the market can take today at the target price
    target_price: float
    legs: dict[int, list[Leg]] = field(default_factory=dict)   # trip_id -> legs

    def tonnes(self, destination: str) -> float:
        return sum(l.tonnes for legs in self.legs.values() for l in legs if l.destination == destination)


# ---------------------------------------------------------------- step 1: capacity
def market_capacity_today(demand_curve, crop, day, fuel, breakeven, imports_t_week=0.0,
                          undeclared_t=0.0, margin=DEFAULT_MARGIN) -> tuple[float, float]:
    """Tonnes of DECLARED local produce the market can absorb today at break-even x margin.

    The demand curve is weekly, so: weekly clearing supply / 7, minus imports
    expected the same day, minus trucks we expect but nobody declared (farmers
    not using AniCast still drive to the trading post). Returns (capacity_t, target_price)."""
    target = breakeven * margin
    weekly = demand_curve.clearing_supply(crop, day, fuel, target)
    capacity = max(0.0, (weekly - imports_t_week) / TRADING_DAYS_PER_WEEK - undeclared_t)
    return capacity, target


# ---------------------------------------------------------------- step 2: who goes to market
def fairness_key(trip: Trip):
    """Market slots are the valuable thing (market price > buyer price).
    Give them first to farmers who were routed LEAST in the last 30 days, then
    first-come-first-served. Rotating like this spreads the cost of a glut
    instead of always landing on the farmers who declare last."""
    return (trip.times_routed_30d, trip.declared_at, trip.trip_id)


def assign_market(trips: list[Trip], capacity_t: float) -> tuple[list[Trip], list[Trip]]:
    """First-fit in fairness order. A truck is not split between market and buyer
    (one driver, one destination); a smaller truck later in the line may still
    fit into the space a big one could not use."""
    to_market, to_route = [], []
    left = capacity_t
    for t in sorted(trips, key=fairness_key):
        if t.tonnes <= left + 1e-9:
            to_market.append(t)
            left -= t.tonnes
        else:
            to_route.append(t)
    return to_market, to_route


# ---------------------------------------------------------------- step 3: which buyer
def assign_buyers(trips: list[Trip], buyers: list[Buyer]) -> dict[int, list[Leg]]:
    """Best-paying buyer first. A routed truck may be split across buyers if no
    single buyer has room (buyers are usually near each other in La Trinidad).
    Whatever no buyer can take becomes a 'market_overflow' leg."""
    remaining = {b.buyer_id: b.capacity_t for b in buyers}
    ranked = sorted(buyers, key=lambda b: -b.price_per_kg)
    plan: dict[int, list[Leg]] = {}
    # Biggest trucks first: they are the hardest to place, so they get first pick of space.
    for t in sorted(trips, key=lambda t: (-t.tonnes, fairness_key(t))):
        need, legs = t.tonnes, []
        # Prefer one buyer who can take the whole load (fewer stops for the driver)...
        whole = next((b for b in ranked if b.crop == t.crop and remaining[b.buyer_id] >= need - 1e-9), None)
        candidates = [whole] if whole else [b for b in ranked if b.crop == t.crop]
        for b in candidates:
            if need <= 1e-9:
                break
            take = min(need, remaining[b.buyer_id])
            if take <= 1e-9:
                continue
            remaining[b.buyer_id] -= take
            need -= take
            legs.append(Leg("buyer", round(take, 3), b.buyer_id, b.name, b.price_per_kg))
        if need > 1e-9:
            legs.append(Leg("market_overflow", round(need, 3)))
        plan[t.trip_id] = legs
    return plan


# ---------------------------------------------------------------- the whole thing
def route_day(crop: str, trips: list[Trip], buyers: list[Buyer], capacity_t: float,
              target_price: float) -> RoutePlan:
    trips = [t for t in trips if t.crop == crop]
    buyers = [b for b in buyers if b.crop == crop and b.capacity_t > 0]
    plan = RoutePlan(crop, capacity_t, target_price)
    to_market, to_route = assign_market(trips, capacity_t)
    for t in to_market:
        plan.legs[t.trip_id] = [Leg("market", t.tonnes)]
    plan.legs.update(assign_buyers(to_route, buyers))
    return plan


def expected_prices(plan: RoutePlan, demand_curve, day, fuel, imports_t_week=0.0, undeclared_t=0.0) -> dict:
    """What the router is worth today: expected market price if every truck went
    to market, vs. with routing. Daily tonnes are scaled back to the weekly curve
    (as if today's volume held all week - a simplification worth knowing)."""
    total = plan.tonnes("market") + plan.tonnes("buyer") + plan.tonnes("market_overflow")
    to_mkt = plan.tonnes("market") + plan.tonnes("market_overflow")
    weekly = lambda t: (t + undeclared_t) * TRADING_DAYS_PER_WEEK + imports_t_week
    return {
        "price_no_router": demand_curve.price_at(plan.crop, day, fuel, weekly(total)),
        "price_with_router": demand_curve.price_at(plan.crop, day, fuel, weekly(to_mkt)),
        "total_t": total, "market_t": to_mkt, "routed_t": plan.tonnes("buyer"),
    }
