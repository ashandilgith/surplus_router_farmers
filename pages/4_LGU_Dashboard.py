"""For DA-CAR, LGU agriculturists, trading-post managers and co-ops."""
import plotly.graph_objects as go
import streamlit as st

from core import db, service
from core.config import ADMIN_PASSCODE
from core.crops import CROPS
from core.ui import LEVEL_COLOR, setup

setup("LGU dashboard")
st.title("LGU / DA dashboard")
if st.session_state.get("admin") is not True:
    code = st.text_input("Passcode", type="password")
    if code != ADMIN_PASSCODE:
        st.stop()
    st.session_state.admin = True

stats = db.registry_stats()
info = service.model_info()
c1, c2, c3 = st.columns(3)
c1.metric("Registered farmers", stats["farmers"])
c2.metric("Plantings logged (app)", stats["plantings"])
c3.metric("Area logged (app)", f"{stats['area_ha']:.1f} ha")
st.caption(f"Models trained through {info['trained_through']}. Estimated registry coverage: "
           + ", ".join(f"{k} {v:.0%}" for k, v in info["coverage"].items()))

st.subheader("Glut risk by crop")
rows = []
for ck, f in service.all_forecasts().items():
    rows.append({"Crop": CROPS[ck].name_en,
                 **{f"{int(r.horizon_weeks)} wk": f"{r.glut_prob:.0%} ({r.level})" for _, r in f.iterrows()}})
st.dataframe(rows, hide_index=True, width="stretch")

st.subheader("Projected arrivals at the trading post")
crop = st.selectbox("Crop", list(CROPS), format_func=lambda k: CROPS[k].name_en)
out = service.supply_outlook(crop, 12)
fig = go.Figure()
fig.add_bar(x=out.target_week, y=out.tonnes, name="Projected tonnes",
            marker_color=["#1E88E5" if k else "#90CAF9" for k in out.known])
fig.add_scatter(x=out.target_week, y=out.normal_tonnes, name="Normal (trailing year)", line=dict(color="#37474F", dash="dot"))
fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="tonnes/week",
                  legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, width="stretch")
st.caption("Dark bars: already planted (from the registry). Light bars: not yet planted, assumes normal.")

div = out[out.divert_tonnes > 0]
if len(div):
    st.error(f"To keep {CROPS[crop].name_en.lower()} at least 20% above break-even, about **{div.divert_tonnes.sum():,.0f} t** "
             f"must go to cold storage, processing or rescue buys over {len(div)} week(s): "
             + ", ".join(f"{r.target_week:%d %b} {r.divert_tonnes:,.0f} t" for _, r in div.iterrows()))
else:
    st.success("No diversion needed at the median forecast.")
st.caption(f"Uses the demand curve: price flexibility for {crop} ≈ {info['flex'][crop]:.2f} "
           "(1% more supply → ~{:.1f}% lower price).".format(info["flex"][crop]))

st.subheader("Outbox (alerts waiting to send)")
st.caption("Message text only; phone numbers and Messenger IDs are hidden here.")
ob = db.pending_messages()
st.dataframe(ob[["channel", "body", "created_at"]] if len(ob) else ob, hide_index=True, width="stretch")
if st.button("Queue this week's harvest alerts"):
    from channels.push_alerts import build_alerts
    st.success(f"Queued {build_alerts()} messages")
    st.rerun()
