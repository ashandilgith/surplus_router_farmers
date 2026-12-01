"""Same-day surplus router — for trading-post staff and the LGU.

Try it: seed demo buyers -> simulate a glut morning -> run the router.
"""
from datetime import date, timedelta

import plotly.graph_objects as go
import streamlit as st

from core import dispatch
from core.config import ADMIN_PASSCODE
from core.crops import CROPS
from core.router import market_capacity_today
from core.ui import setup

setup("Trading post router")
st.title("Same-day surplus router")
if st.session_state.get("admin") is not True:
    code = st.text_input("Passcode", type="password")
    if code != ADMIN_PASSCODE:
        st.stop()
    st.session_state.admin = True

c1, c2 = st.columns(2)
day = c1.date_input("Market day", value=date.today() + timedelta(days=1))
crop = c2.selectbox("Crop", list(CROPS), format_func=lambda k: CROPS[k].name_en)

ctx = dispatch.context(crop)
cap, target = market_capacity_today(ctx["demand"], crop, day, ctx["fuel"], ctx["breakeven"], ctx["imports_t_week"],
                                    ctx["undeclared_t"])
st.markdown(f"Room for about **{cap:,.0f} t** of *declared* {CROPS[crop].name_en.lower()} today at "
            f"**₱{target:.1f}/kg** (break-even ₱{ctx['breakeven']:.1f} × 1.1), after reserving "
            f"~{ctx['undeclared_t']:,.0f} t for trucks from farmers not on AniCast.")

with st.expander("Buyers with booked capacity", expanded=False):
    b = dispatch.list_buyers()
    st.dataframe(b[b.crop == crop] if len(b) else b, hide_index=True, width="stretch")
    with st.form("buyer"):
        n = st.text_input("Name")
        k = st.selectbox("Type", ["processor", "cold_storage", "institutional", "lgu_rescue"])
        cp = st.number_input("Capacity (t/day)", min_value=0.0, value=20.0)
        pr = st.number_input("Price paid (₱/kg)", min_value=0.0, value=round(ctx["breakeven"] * 0.9, 1))
        if st.form_submit_button("Add buyer") and n:
            dispatch.add_buyer(n, k, crop, cp, pr)
            st.rerun()
    if st.button("Seed demo buyers (all crops)"):
        dispatch.seed_demo_buyers()
        st.rerun()

st.subheader("Trucks declared for this day")
d1, d2 = st.columns(2)
over = d1.slider("Demo: oversupply vs capacity", 1.0, 1.8, 1.2, 0.1)
if d2.button("Simulate a glut morning (demo trucks)"):
    n = dispatch.simulate_glut_morning(day, crop, over, seed=int(over * 10))
    st.success(f"Added {n} demo trucks")
    st.rerun()

view = dispatch.day_view(day)
view = view[view.crop == crop] if len(view) else view
pending = view[view.status == "pending"] if len(view) else view
st.caption(f"{view.trip.nunique() if len(view) else 0} trucks · {view.drop_duplicates('trip').tonnes.sum() if len(view) else 0:,.0f} t declared · "
           f"{pending.trip.nunique() if len(pending) else 0} waiting for a route")

if st.button("Run the router now", type="primary", disabled=len(pending) == 0):
    r = dispatch.run_router(day, [crop]).get(crop)
    if r:
        st.session_state["last_run"] = r
    st.rerun()

r = st.session_state.get("last_run")
if len(view) and (view.status == "routed").any():
    routed = view.dropna(subset=["destination"])
    tot = routed.groupby("destination").leg_t.sum()
    m, bu, ov = tot.get("market", 0.0), tot.get("buyer", 0.0), tot.get("market_overflow", 0.0)
    k1, k2, k3 = st.columns(3)
    k1.metric("To market", f"{m:,.0f} t")
    k2.metric("Routed to buyers", f"{bu:,.0f} t")
    k3.metric("Overflow (no buyer room)", f"{ov:,.0f} t")
    if r:
        st.markdown(f"Expected market price: **₱{r['price_no_router']:.1f}/kg without the router → "
                    f"₱{r['price_with_router']:.1f}/kg with it** (target ₱{r['target_price']:.1f}).")
    fig = go.Figure(go.Bar(x=[m, bu, ov], y=["Market", "Buyers", "Overflow"], orientation="h",
                           marker_color=["#1E88E5", "#2E7D32", "#C62828"]))
    fig.add_vline(x=cap, line_dash="dot", annotation_text="market capacity")
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="tonnes")
    st.plotly_chart(fig, width="stretch")
    if ov > 0:
        st.warning(f"{ov:,.0f} t had no buyer room and will push the market price down. Book more buyer capacity.")
    st.dataframe(routed[["trip", "tonnes", "destination", "leg_t", "buyer", "price_per_kg"]],
                 hide_index=True, width="stretch")
