"""Glue between the pure router (core/router.py) and the real world:
the database, today's market context, and the messages farmers receive.

Daily rhythm (Asia/Manila):
  evening/night  farmers text  BIYAHE REPOLYO 3  ->  declare_trip()
  04:00          batch job      python -m channels.run_router  ->  run_router(today)
                 every farmer gets a route by SMS/Messenger
  after 04:00    late declarations are routed one at a time into whatever
                 market and buyer capacity is left  ->  route_late_trip()
"""
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sqlalchemy import and_, func, select

from core import db, service
from core.crops import CROPS, breakeven
from core.router import (Buyer, Leg, Trip, expected_prices, market_capacity_today,
                         route_day)

MNL = ZoneInfo("Asia/Manila")
DECLARE_SAME_DAY_BEFORE_HOUR = 6     # declared before 06:00 -> today's market; else tomorrow


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def market_day_for(declared_local: datetime) -> date:
    return declared_local.date() if declared_local.hour < DECLARE_SAME_DAY_BEFORE_HOUR \
        else declared_local.date() + timedelta(days=1)


# ------------------------------------------------------------ market context
def context(crop: str) -> dict:
    """Fuel, imports and break-even the router needs. Uses the latest week in the
    data (synthetic now; trading-post feed later)."""
    m = service.market()
    m = m[m.crop == crop].sort_values("week")
    fuel = float(m.fuel_index.iloc[-1])
    b = service._bundle()
    # Trucks we expect today but that nobody declared: projected arrivals (from the
    # planting registry, already scaled up by coverage) x the share NOT using AniCast.
    proj = b["supply"].project(service.planting_with_live_registry(), crop, 1, service.as_of())
    coverage = min(1.0, b["supply"].coverage[crop])
    undeclared = float(proj.tonnes.iloc[0]) / 7 * (1 - coverage)
    return {"fuel": fuel, "imports_t_week": float(m.imports_t.tail(4).mean()), "undeclared_t": undeclared,
            "breakeven": breakeven(crop, fuel), "demand": b["demand"]}


# ------------------------------------------------------------ declaring
def declare_trip(farmer_key: str, crop: str, tonnes: float, declared_local: datetime | None = None,
                 notify: bool = True):
    """Returns (trip_id, market_day, late) where late is None if the trip waits for
    the morning batch, else (legs, expected_market_price) because it was routed now.
    notify=False when the caller replies directly (e.g. the SMS answer IS the route)."""
    declared_local = declared_local or datetime.now(MNL)
    day = market_day_for(declared_local)
    with db.engine.begin() as c:
        trip_id = c.execute(db.trips.insert().values(
            farmer_key=farmer_key, crop=crop, tonnes=tonnes, trip_date=day,
            declared_at=declared_local.replace(tzinfo=None), status="pending")).inserted_primary_key[0]
    late = route_late_trip(trip_id, notify) if _already_ran(day, crop) else None
    return trip_id, day, late


def _already_ran(day, crop) -> bool:
    with db.engine.connect() as c:
        return c.execute(select(db.router_runs).where(
            and_(db.router_runs.c.trip_date == day, db.router_runs.c.crop == crop))).first() is not None


# ------------------------------------------------------------ loading inputs
def _times_routed_30d(conn, farmer_key, day) -> int:
    q = (select(func.count(func.distinct(db.trips.c.id)))
         .select_from(db.trips.join(db.routes, db.routes.c.trip_id == db.trips.c.id))
         .where(and_(db.trips.c.farmer_key == farmer_key, db.routes.c.destination == "buyer",
                     db.trips.c.trip_date >= day - timedelta(days=30), db.trips.c.trip_date < day)))
    return int(conn.execute(q).scalar() or 0)


def _pending_trips(conn, day, crop) -> list[Trip]:
    rows = conn.execute(select(db.trips).where(and_(
        db.trips.c.trip_date == day, db.trips.c.crop == crop, db.trips.c.status == "pending"))).mappings().all()
    return [Trip(r["id"], r["farmer_key"], r["crop"], r["tonnes"], r["declared_at"],
                 _times_routed_30d(conn, r["farmer_key"], day)) for r in rows]


def _buyers_left(conn, day, crop) -> list[Buyer]:
    rows = conn.execute(select(db.buyers).where(and_(db.buyers.c.crop == crop, db.buyers.c.active == 1))).mappings().all()
    used = dict(conn.execute(
        select(db.routes.c.buyer_id, func.sum(db.routes.c.tonnes))
        .select_from(db.routes.join(db.trips, db.routes.c.trip_id == db.trips.c.id))
        .where(and_(db.trips.c.trip_date == day, db.routes.c.destination == "buyer"))
        .group_by(db.routes.c.buyer_id)).all())
    return [Buyer(r["id"], r["name"], r["kind"], r["crop"], max(0.0, r["capacity_t_day"] - used.get(r["id"], 0.0)),
                  r["price_per_kg"]) for r in rows]


def _market_used(conn, day, crop) -> float:
    return float(conn.execute(
        select(func.coalesce(func.sum(db.routes.c.tonnes), 0.0))
        .select_from(db.routes.join(db.trips, db.routes.c.trip_id == db.trips.c.id))
        .where(and_(db.trips.c.trip_date == day, db.trips.c.crop == crop,
                    db.routes.c.destination.in_(["market", "market_overflow"])))).scalar())


# ------------------------------------------------------------ running
def _save(conn, plan_legs: dict[int, list[Leg]]):
    for trip_id, legs in plan_legs.items():
        for l in legs:
            conn.execute(db.routes.insert().values(trip_id=trip_id, destination=l.destination, buyer_id=l.buyer_id,
                                                   tonnes=l.tonnes, price_per_kg=l.price_per_kg, created_at=_now()))
        conn.execute(db.trips.update().where(db.trips.c.id == trip_id).values(status="routed"))


def run_router(day: date, crops=None, notify=True) -> dict:
    """Morning batch: route every pending trip for `day`, crop by crop."""
    out = {}
    for crop in crops or CROPS:
        ctx = context(crop)
        cap, target = market_capacity_today(ctx["demand"], crop, day, ctx["fuel"], ctx["breakeven"],
                                            ctx["imports_t_week"], ctx["undeclared_t"])
        first_run = not _already_ran(day, crop)
        with db.engine.begin() as conn:
            if first_run:
                conn.execute(db.router_runs.insert().values(trip_date=day, crop=crop, capacity_t=cap,
                                                            target_price=target, ran_at=_now()))
            trips = _pending_trips(conn, day, crop)
            if not trips:
                continue
            buyers = _buyers_left(conn, day, crop)
            plan = route_day(crop, trips, buyers, max(0.0, cap - _market_used(conn, day, crop)), target)
            _save(conn, plan.legs)
        prices = expected_prices(plan, ctx["demand"], day, ctx["fuel"], ctx["imports_t_week"], ctx["undeclared_t"])
        if notify:
            for t in trips:
                _notify(t.farmer_key, t.trip_id, crop, day, plan.legs[t.trip_id], prices["price_with_router"])
        out[crop] = {"capacity_t": cap, "target_price": target, "trips": len(trips), **prices}
    return out


def route_late_trip(trip_id: int, notify: bool = True):
    """A trip declared after the morning batch gets whatever capacity is left."""
    with db.engine.begin() as conn:
        r = conn.execute(select(db.trips).where(db.trips.c.id == trip_id)).mappings().first()
        day, crop = r["trip_date"], r["crop"]
        run = conn.execute(select(db.router_runs).where(and_(
            db.router_runs.c.trip_date == day, db.router_runs.c.crop == crop))).mappings().first()
        trip = Trip(r["id"], r["farmer_key"], crop, r["tonnes"], r["declared_at"],
                    _times_routed_30d(conn, r["farmer_key"], day))
        left = max(0.0, run["capacity_t"] - _market_used(conn, day, crop))
        plan = route_day(crop, [trip], _buyers_left(conn, day, crop), left, run["target_price"])
        _save(conn, plan.legs)
    ctx = context(crop)
    with db.engine.connect() as conn:
        used = _market_used(conn, day, crop)
    price = ctx["demand"].price_at(crop, day, ctx["fuel"], 7 * (used + ctx["undeclared_t"]) + ctx["imports_t_week"])
    if notify:
        _notify(trip.farmer_key, trip_id, crop, day, plan.legs[trip_id], price)
    return plan.legs[trip_id], price


# ------------------------------------------------------------ messages
def route_text(crop, day, legs: list[Leg], market_price: float, lang="fil") -> str:
    name = CROPS[crop].name_fil if lang == "fil" else CROPS[crop].name_en
    parts = []
    for l in legs:
        if l.destination == "market":
            parts.append((f"{l.tonnes:g}t -> trading post (tantya ~P{market_price:.0f}/kg)" if lang == "fil"
                          else f"{l.tonnes:g}t -> trading post (expect ~P{market_price:.0f}/kg)"))
        elif l.destination == "buyer":
            parts.append(f"{l.tonnes:g}t -> {l.buyer_name} P{l.price_per_kg:.0f}/kg")
        else:
            parts.append((f"{l.tonnes:g}t -> trading post, PERO sobra ang suplay: mababa ang presyo" if lang == "fil"
                          else f"{l.tonnes:g}t -> trading post, BUT oversupplied: low price likely"))
    head = f"RUTA AniCast {day:%d %b} {name}: " if lang == "fil" else f"AniCast ROUTE {day:%d %b} {name}: "
    return head + "; ".join(parts)


def _notify(farmer_key, trip_id, crop, day, legs, market_price):
    f = db.get_farmer(farmer_key)
    lang = (f or {}).get("language") or "fil"
    body = route_text(crop, day, legs, market_price, lang)
    for ct in db.contacts_for(farmer_key):
        db.queue_message(ct["channel"], ct["address"], body)


# ------------------------------------------------------------ views + demo helpers
def day_view(day: date) -> pd.DataFrame:
    with db.engine.connect() as c:
        q = (select(db.trips.c.id.label("trip"), db.trips.c.crop, db.trips.c.tonnes, db.trips.c.declared_at,
                    db.trips.c.status, db.routes.c.destination, db.routes.c.tonnes.label("leg_t"),
                    db.buyers.c.name.label("buyer"), db.routes.c.price_per_kg)
             .select_from(db.trips.outerjoin(db.routes, db.routes.c.trip_id == db.trips.c.id)
                          .outerjoin(db.buyers, db.buyers.c.id == db.routes.c.buyer_id))
             .where(db.trips.c.trip_date == day).order_by(db.trips.c.id))
        return pd.read_sql(q, c)


def list_buyers() -> pd.DataFrame:
    with db.engine.connect() as c:
        return pd.read_sql(select(db.buyers), c)


def add_buyer(name, kind, crop, capacity_t_day, price_per_kg, contact=None):
    with db.engine.begin() as c:
        c.execute(db.buyers.insert().values(name=name, kind=kind, crop=crop, capacity_t_day=capacity_t_day,
                                            price_per_kg=price_per_kg, contact=contact, active=1))


def seed_demo_buyers():
    """Clearly fake buyers so the page can be tried. Prices ~85-95% of break-even."""
    if not list_buyers().empty:
        return
    demo = [("DEMO Highland Cold Storage", "cold_storage", "cabbage", 40, 0.90),
            ("DEMO Kimchi & Coleslaw Processor", "processor", "cabbage", 25, 0.85),
            ("DEMO School Feeding Program", "institutional", "carrot", 20, 0.95),
            ("DEMO Juice & Puree Plant", "processor", "carrot", 30, 0.85),
            ("DEMO Chips Processor", "processor", "potato", 25, 0.90),
            ("DEMO LGU Rescue Buy", "lgu_rescue", "pechay", 15, 0.85)]
    for name, kind, crop, cap, share in demo:
        add_buyer(name, kind, crop, cap, round(breakeven(crop, 1.0) * share, 1), "demo")


def simulate_glut_morning(day: date, crop: str, oversupply: float = 1.2, seed: int = 0) -> int:
    """Create demo farmers + trucks totalling `oversupply` x today's market capacity."""
    from core import identity
    rng = np.random.default_rng(seed)
    ctx = context(crop)
    cap, _ = market_capacity_today(ctx["demand"], crop, day, ctx["fuel"], ctx["breakeven"], ctx["imports_t_week"],
                                   ctx["undeclared_t"])
    total, n = 0.0, 0
    start = datetime.combine(day - timedelta(days=1), datetime.min.time()).replace(hour=17)
    while total < cap * oversupply:
        key = identity.farmer_key("brgy", f"DEMO{seed}{crop}{n}")
        if not db.get_farmer(key):
            db.create_farmer(key, "brgy", f"{n:04d}"[-4:], f"Demo farmer {n}", "La Trinidad", None, None, "fil")
        t = float(rng.choice([2.0, 3.0, 4.0, 6.0]))
        with db.engine.begin() as c:
            c.execute(db.trips.insert().values(farmer_key=key, crop=crop, tonnes=t, trip_date=day,
                                               declared_at=start + timedelta(minutes=int(rng.integers(0, 600))),
                                               status="pending"))
        total += t
        n += 1
    return n
