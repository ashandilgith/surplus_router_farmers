import os
import tempfile

os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/test.db")

from datetime import date, timedelta

import numpy as np
import pandas as pd

from core import db, identity
from core.assistant import _area_ha, handle
from ml import synth
from ml.features import FEATURES, crop_frame, make_features


def test_id_hash_is_stable_and_normalised():
    a = identity.farmer_key("philsys", "1234-5678-9012-3456")
    b = identity.farmer_key("philsys", "1234 5678 9012 3456")
    assert a == b and len(a) == 64 and "1234" not in a


def test_id_hash_depends_on_type_and_secret():
    n = "141101012000123"
    assert identity.farmer_key("rsbsa", n) != identity.farmer_key("voters", n)
    assert identity.farmer_key("rsbsa", n, "s1") != identity.farmer_key("rsbsa", n, "s2")


def test_id_validation():
    assert identity.validate("philsys", "1234567890123456")[0]
    assert not identity.validate("philsys", "12345")[0]


def test_area_parsing():
    assert _area_ha(["0.5"]) == 0.5
    assert abs(_area_ha(["2000sqm"]) - 0.2) < 1e-9
    assert abs(_area_ha(["2000", "sqm"]) - 0.2) < 1e-9
    assert _area_ha(["abc"]) is None


def test_no_future_leakage():
    """Changing anything AFTER the origin week must not change that week's features."""
    mk, pl = synth.generate(seed=1)
    origin = pd.Timestamp("2024-03-04")
    base = make_features(crop_frame(mk, pl, "cabbage"), "cabbage", 8)
    mk2, pl2 = mk.copy(), pl.copy()
    fut = mk2.week > origin
    mk2.loc[fut, ["price", "arrivals_t", "imports_t", "fuel_index", "rain_mm"]] *= 3.0
    pl2.loc[pl2.week > origin, "area_registered_ha"] *= 3.0
    pert = make_features(crop_frame(mk2, pl2, "cabbage"), "cabbage", 8)
    a = base[base.origin_week == origin][FEATURES].to_numpy(dtype=float)
    b = pert[pert.origin_week == origin][FEATURES].to_numpy(dtype=float)
    assert np.allclose(a, b, equal_nan=True)


def test_sms_flow_and_red_alert():
    phone = "+639990000001"
    r = handle("REG RSBSA 141101012000999 Atok", "sms", phone)
    assert r.text.startswith("Registered")
    assert "Logged" in handle("PLANT CABBAGE 0.5", "sms", phone).text
    # same phone over voice is recognised
    assert "register" not in handle("ALERTS", "voice", phone).text.lower()
    # back-date a planting so harvest lands ~8 weeks out (synthetic data has a red cabbage week there)
    f = db.farmer_by_contact("sms", phone)
    db.add_planting(f["farmer_key"], "cabbage", 1.0, date.today() - timedelta(weeks=5))
    from channels.push_alerts import build_alerts
    assert build_alerts() >= 1
    assert db.pending_messages().body.str.contains("ALERT").any()


# ---------------------------------------------------------------- surplus router
from datetime import datetime

from core.router import Buyer, Trip, assign_market, route_day


def _trip(i, t, routed=0, minute=0):
    return Trip(i, f"f{i}", "cabbage", t, datetime(2026, 12, 1, 20, minute), routed)


def test_market_never_over_capacity_and_every_tonne_has_a_place():
    trips = [_trip(i, t, minute=i) for i, t in enumerate([4, 3, 6, 2, 4, 3])]   # 22 t
    buyers = [Buyer(1, "A", "processor", "cabbage", 5, 14.0), Buyer(2, "B", "cold_storage", "cabbage", 3, 15.0)]
    plan = route_day("cabbage", trips, buyers, capacity_t=12, target_price=18)
    assert plan.tonnes("market") <= 12
    assert abs(plan.tonnes("market") + plan.tonnes("buyer") + plan.tonnes("market_overflow") - 22) < 1e-9
    # buyers never above their capacity
    used = {}
    for legs in plan.legs.values():
        for l in legs:
            if l.destination == "buyer":
                used[l.buyer_id] = used.get(l.buyer_id, 0) + l.tonnes
    assert used.get(1, 0) <= 5 and used.get(2, 0) <= 3


def test_best_paying_buyer_used_first():
    trips = [_trip(1, 3)]
    buyers = [Buyer(1, "cheap", "processor", "cabbage", 10, 12.0), Buyer(2, "dear", "cold_storage", "cabbage", 10, 15.0)]
    plan = route_day("cabbage", trips, buyers, capacity_t=0, target_price=18)
    assert plan.legs[1][0].buyer_name == "dear"


def test_fairness_rotates_market_slots():
    # Farmer 2 declared later but was routed less recently -> gets the one market slot.
    early_often_routed = _trip(1, 3, routed=2, minute=0)
    late_never_routed = _trip(2, 3, routed=0, minute=30)
    to_market, to_route = assign_market([early_often_routed, late_never_routed], capacity_t=3)
    assert [t.trip_id for t in to_market] == [2] and [t.trip_id for t in to_route] == [1]


def test_clearing_supply_inverts_price_at():
    from core import service
    dc = service._bundle()["demand"]
    s = dc.clearing_supply("carrot", "2026-12-07", 1.1, 30.0)
    assert abs(dc.price_at("carrot", "2026-12-07", 1.1, s) - 30.0) < 1e-6


def test_sms_trip_gets_routed_message():
    from core import db, dispatch
    phone = "+639990000777"
    handle("REG RSBSA 141101012000777 Atok", "sms", phone)
    dispatch.seed_demo_buyers()
    r = handle("TRIP CABBAGE 3", "sms", phone)
    assert "Logged 3t" in r.text or "ROUTE" in r.text
    day = dispatch.market_day_for(datetime.now(dispatch.MNL))
    dispatch.run_router(day, ["cabbage"])
    assert db.pending_messages().body.str.contains("ROUTE").any()
