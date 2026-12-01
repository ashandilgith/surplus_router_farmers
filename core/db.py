"""Tiny data-access layer on SQLAlchemy Core.

SQLite now; the same code works on Cloud SQL Postgres by changing DATABASE_URL.
"""
from datetime import date, datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import (Column, Date, DateTime, Float, ForeignKey, Integer,
                        MetaData, String, Table, create_engine, func, select)

from core.config import DATABASE_URL, DATA_DIR
from core.crops import CROPS

DATA_DIR.mkdir(parents=True, exist_ok=True)
engine = create_engine(DATABASE_URL, future=True)
meta = MetaData()

farmers = Table(
    "farmers", meta,
    Column("farmer_key", String(64), primary_key=True),   # HMAC of ID, never the ID itself
    Column("id_type", String(16), nullable=False),
    Column("id_last4", String(4), nullable=False),
    Column("display_name", String(80)),
    Column("municipality", String(40), nullable=False),
    Column("barangay", String(60)),
    Column("phone", String(20)),                           # optional, for SMS alerts later
    Column("language", String(8), default="fil"),
    Column("consent_at", DateTime, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

plantings = Table(
    "plantings", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("farmer_key", String(64), ForeignKey("farmers.farmer_key"), nullable=False),
    Column("crop", String(20), nullable=False),
    Column("area_ha", Float, nullable=False),
    Column("planted_on", Date, nullable=False),
    Column("expected_harvest", Date, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

# One farmer can reach us from several channels: an SMS number, a Messenger
# PSID, a voice caller ID. Each address is linked to the same farmer_key.
contacts = Table(
    "contacts", meta,
    Column("channel", String(12), primary_key=True),     # sms | messenger | voice | web
    Column("address", String(64), primary_key=True),     # phone number or PSID
    Column("farmer_key", String(64), ForeignKey("farmers.farmer_key"), nullable=False),
    Column("created_at", DateTime, nullable=False),
)

# Messages waiting to be pushed (weekly alert job writes here; a sender drains it).
outbox = Table(
    "outbox", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("channel", String(12), nullable=False),
    Column("address", String(64), nullable=False),
    Column("body", String(640), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("sent_at", DateTime),
)

# ---- same-day surplus router -------------------------------------------
# Buyers book capacity per crop per day (a standing booking; edit to change).
buyers = Table(
    "buyers", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(80), nullable=False),
    Column("kind", String(20), nullable=False),          # processor | cold_storage | institutional | lgu_rescue
    Column("crop", String(20), nullable=False),
    Column("capacity_t_day", Float, nullable=False),
    Column("price_per_kg", Float, nullable=False),
    Column("contact", String(60)),
    Column("active", Integer, nullable=False, default=1),
)

# A declared truckload headed to the trading post on `trip_date`.
trips = Table(
    "trips", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("farmer_key", String(64), ForeignKey("farmers.farmer_key"), nullable=False),
    Column("crop", String(20), nullable=False),
    Column("tonnes", Float, nullable=False),
    Column("trip_date", Date, nullable=False),
    Column("declared_at", DateTime, nullable=False),
    Column("status", String(12), nullable=False, default="pending"),  # pending | routed
)

# Where each trip was sent. A routed truck can be split over several buyers.
routes = Table(
    "routes", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("trip_id", Integer, ForeignKey("trips.id"), nullable=False),
    Column("destination", String(16), nullable=False),    # market | buyer | market_overflow
    Column("buyer_id", Integer, ForeignKey("buyers.id")),
    Column("tonnes", Float, nullable=False),
    Column("price_per_kg", Float),
    Column("created_at", DateTime, nullable=False),
)

# One row per crop per day once the morning batch has run (later trips are routed one by one).
router_runs = Table(
    "router_runs", meta,
    Column("trip_date", Date, primary_key=True),
    Column("crop", String(20), primary_key=True),
    Column("capacity_t", Float, nullable=False),
    Column("target_price", Float, nullable=False),
    Column("ran_at", DateTime, nullable=False),
)

meta.create_all(engine)


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def get_farmer(key: str):
    with engine.connect() as c:
        row = c.execute(select(farmers).where(farmers.c.farmer_key == key)).mappings().first()
        return dict(row) if row else None


def create_farmer(key, id_type, id_last4, display_name, municipality, barangay, phone, language):
    with engine.begin() as c:
        c.execute(farmers.insert().values(
            farmer_key=key, id_type=id_type, id_last4=id_last4, display_name=display_name or None,
            municipality=municipality, barangay=barangay or None, phone=phone or None,
            language=language, consent_at=_now(), created_at=_now()))


def add_planting(key: str, crop: str, area_ha: float, planted_on: date) -> date:
    harvest = planted_on + timedelta(weeks=CROPS[crop].maturity_weeks)
    with engine.begin() as c:
        c.execute(plantings.insert().values(
            farmer_key=key, crop=crop, area_ha=area_ha, planted_on=planted_on,
            expected_harvest=harvest, created_at=_now()))
    return harvest


def farmer_plantings(key: str) -> pd.DataFrame:
    with engine.connect() as c:
        return pd.read_sql(select(plantings).where(plantings.c.farmer_key == key)
                           .order_by(plantings.c.planted_on.desc()), c)


def all_plantings() -> pd.DataFrame:
    with engine.connect() as c:
        return pd.read_sql(select(plantings.c.crop, plantings.c.area_ha, plantings.c.planted_on), c)


def registry_stats() -> dict:
    with engine.connect() as c:
        n_f = c.execute(select(func.count()).select_from(farmers)).scalar()
        n_p = c.execute(select(func.count()).select_from(plantings)).scalar()
        ha = c.execute(select(func.coalesce(func.sum(plantings.c.area_ha), 0))).scalar()
    return {"farmers": n_f, "plantings": n_p, "area_ha": float(ha)}


def link_contact(channel: str, address: str, key: str):
    with engine.begin() as c:
        c.execute(contacts.delete().where((contacts.c.channel == channel) & (contacts.c.address == address)))
        c.execute(contacts.insert().values(channel=channel, address=address, farmer_key=key, created_at=_now()))


def farmer_by_contact(channel: str, address: str):
    with engine.connect() as c:
        k = c.execute(select(contacts.c.farmer_key).where(
            (contacts.c.channel == channel) & (contacts.c.address == address))).scalar()
    return get_farmer(k) if k else None


def contacts_for(key: str) -> list[dict]:
    with engine.connect() as c:
        return [dict(r) for r in c.execute(select(contacts).where(contacts.c.farmer_key == key)).mappings()]


def queue_message(channel: str, address: str, body: str):
    with engine.begin() as c:
        c.execute(outbox.insert().values(channel=channel, address=address, body=body, created_at=_now()))


def pending_messages() -> pd.DataFrame:
    with engine.connect() as c:
        return pd.read_sql(select(outbox).where(outbox.c.sent_at.is_(None)), c)


def mark_sent(ids: list[int]):
    with engine.begin() as c:
        c.execute(outbox.update().where(outbox.c.id.in_(ids)).values(sent_at=_now()))


def upcoming_harvests() -> pd.DataFrame:
    with engine.connect() as c:
        return pd.read_sql(select(plantings), c)
